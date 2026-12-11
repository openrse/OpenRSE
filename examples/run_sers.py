"""Run sers on HSTU / Beauty using OpenRSE. Adapted from PR #6."""
from __future__ import annotations

# Standalone task-interpreter worker; intentionally independent of the OpenRSE installation.
_CHECKPOINT_WORKER = r'''
import hashlib
import importlib
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

def load_model(request):
    root = Path(request["workspace"]).resolve()
    sys.path.insert(0, str(root))

    def resolve(symbol):
        module, name = symbol.split(":")
        target = (root / (module + ".py")).resolve()
        if target.parent != root or not target.is_file():
            raise ValueError("Missing workspace checkpoint interface: " + module)
        obj = importlib.import_module(module)
        if Path(obj.__file__).resolve() != target:
            raise ValueError("Checkpoint interface imported from outside the workspace")
        return getattr(obj, name)

    state = torch.load(request["checkpoint"], map_location="cpu", weights_only=True)
    model = resolve(request["model_factory"])(**state["model_config"])
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval(), resolve(request["pad_batch"])

@torch.no_grad()
def predict(request, dest):
    """Worker sees projected histories and user IDs, never the scoring labels."""
    torch.set_num_threads(2)
    torch.manual_seed(request["seed"])
    root = Path(request["train"])
    ids = np.asarray(request["ids"])
    users, offsets, items, times = [np.load(root / (name + ".npy"))
                                   for name in ("user_ids", "offsets", "items", "timestamps")]
    index = {int(uid): pos for pos, uid in enumerate(users)}
    model, pad = load_model(request)
    output = []
    for start in range(0, len(ids), 64):
        batch = [index[int(uid)] for uid in ids[start:start + 64]]
        slices = [slice(offsets[i], offsets[i + 1]) for i in batch]
        arrays = pad([items[s] for s in slices], [times[s] for s in slices], model.max_length)
        scores = model.score_hidden(model.query(*(torch.as_tensor(x) for x in arrays)))
        output.append(scores.float().cpu().numpy())
    np.savez(dest, ids=ids, logits=np.concatenate(output))

payload = json.load(sys.stdin)
predict(payload, sys.argv[1])
'''

import json
import subprocess
import tempfile
from pathlib import Path

from pydantic import Field

from openrse.contracts import Contract
from openrse.execution.check_runner import observer_environment

SYMBOL = r"^[A-Za-z]\w*:[A-Za-z]\w*$"


class CheckpointOptions(Contract):
    model_factory: str = Field(pattern=SYMBOL)
    pad_batch: str = Field(pattern=SYMBOL)


def run_observer(services, request, payload, settings, dest, mode):
    if mode != 'screen':
        raise ValueError("Unsupported observer mode")
    scenario = request.ctx.scenario
    if scenario.executor != "local":
        raise ValueError("The sequence observer requires a local task interpreter")
    payload = {**payload, "mode": mode, "model_factory": settings.model_factory,
               "pad_batch": settings.pad_batch}
    ledger = getattr(services.runner, "ledger", None)
    timeout = min(300, scenario.command_timeout)
    if ledger:
        ledger.check()
        timeout = min(timeout, ledger.remaining_seconds())
    log = request.artifacts.parent / (mode + "-observer.log")
    with tempfile.TemporaryDirectory() as tmp, log.open("w") as stdout:
        subprocess.run([scenario.python, "-I", "-B", "-c", _CHECKPOINT_WORKER, str(dest)],
                       input=json.dumps(payload), text=True, stdout=stdout, stderr=stdout,
                       cwd=tmp, env=observer_environment(), timeout=timeout, check=True)



"""Read the persisted nominations, selections, and formal results as one journal."""
import math

from openrse.contracts import CapabilityUpdate, ExperimentPlan, ExperimentResult, ResearchContext, UpdateReceipt
from openrse.evolution.interfaces import UpdateInput
from openrse.methods import MethodServices, RoundDirective
from openrse.orchestrator import GreedySearchPolicy
from openrse.runtime.workspace import source_digest
from openrse.workflow import write_json


def journal(store, last):
    pool, decisions = {}, []
    objective = None
    active = None
    for n in range(1, int(last) + 1):
        rid = f"{n:03d}"
        pool.update(store.get(f"sers:probes:{rid}", {}))
        decision = store.get(f"sers:decision:{rid}")
        if not decision:
            continue
        current = decision.get("objective")
        if current is None:
            # Pre-migration decisions did not embed an objective. Read their own frozen scenario.
            scenario = store.get(f"round:{rid}:context", {}).get("scenario") or store.get("config", {})["scenario"]
            current = {"metric": scenario["metric"], "direction": scenario["direction"]}
        if objective is not None and objective != current:
            raise ValueError("Cannot merge different formal objectives into one journal")
        objective = current
        settlement = store.get(f"sers:settlement:{rid}")
        if settlement:
            decision["settlement"] = settlement
            active = settlement["active"]
        review = store.get(f"sers:review:{rid}")
        if review:
            decision["review"] = review
        decisions.append(decision)
        row = pool[decision["selected"]]
        if decision["action"] in ("promote", "reactivate"):
            result = store.get(f"result:exp-{rid}")
            if result:
                if result["status"] == "success" and result["code_version"] != row["code_version"]:
                    raise ValueError("Formal measurement does not match the promoted probe source")
                score = result["metrics"].get(current["metric"])
                if result["status"] == "success" and (type(score) not in (float, int) or not math.isfinite(score)):
                    raise ValueError("Invalid formal measurement: " + current["metric"])
                outcome = {
                    "experiment": result["experiment_id"],
                    "status": result["status"],
                    **current,
                    "score": score,
                    "code_version": result["code_version"],
                    "protocol": result["protocol_id"],
                }
                row.setdefault("formal_history", []).append(outcome)
                row["formal"] = outcome
    return {"candidates": pool, "decisions": decisions, "active": active, "objective": objective}


def eligible_candidates(history):
    return {key: row for key, row in history["candidates"].items()
            if row["status"] == "success" and row.get("code_version") and row.get("proxy")
            and math.isfinite(row["proxy"]["value"])
            and row.get("formal", {}).get("status", "success") == "success"}


def carry_over(store, last):
    """Return frozen proposals so normal workflow validation sees the whole pool."""
    prior = {}
    for key, row in eligible_candidates(journal(store, last)).items():
        specs = store.get(row["proposal_reference"], [])
        found = [p for p in specs if p["proposal_id"] == key]
        if len(found) != 1:
            raise ValueError("Historical nomination missing or ambiguous: " + key)
        prior[key] = found[0]
    return prior


def verified_origin(services, ctx, row, proposal, *, formal=False):
    """Validate the original frozen context, then use the stock cached execution checks."""
    store = services.store
    kind, name = ("formal", row["formal"]["experiment"]) if formal else ("probe", row["probe"])
    plan = ExperimentPlan.model_validate(store.get("execution_plan:" + name))
    old = ResearchContext.model_validate(store.get(f"round:{plan.round_id}:context"))
    raw = store.get("result:" + name)
    if (not raw or plan.kind != kind or plan.experiment_id != name or plan.proposal != proposal
            or old.run_dir != ctx.run_dir or old.scenario != ctx.scenario
            or old.round_id != plan.round_id or int(old.round_id) >= int(ctx.round_id)
            or plan.protocol_id != ctx.scenario.protocol_id or not old.champion
            or old.champion.experiment_id != plan.parent_id
            or source_digest(old.champion.artifacts.workspace) != old.champion.code_version
            or (not formal and (row["round"] != plan.round_id or row["parent"] != plan.parent_id))):
        raise ValueError("Historical experiment provenance changed: " + name)
    if (raw.get("status") != "success" or raw.get("disposition") != "measured"
            or not raw.get("checks_passed") or raw.get("code_version") != row["code_version"]
            or raw.get("evaluated_code_version") != row["code_version"]
            or raw.get("parent_code_version") != old.champion.code_version):
        raise ValueError("Historical experiment measurement changed: " + name)
    # A persisted result is mandatory. ExecutionModule.run returns through _cached
    # (source, attempts, artifacts, frozen metrics and step identities); no job is launched.
    result = services.run_experiment(plan, old)
    metric = ctx.scenario.metric if formal else row["proxy"]["metric"]
    expected = row["formal"]["score"] if formal else row["proxy"]["value"]
    if result.metrics.get(metric) != expected:
        raise ValueError("Journal disagrees with historical measurement: " + name)
    return plan, result


def validate_pool(config, leaves):
    if not {"generate_proposals.sers_specialists", "select_proposal.sers_journal_ranking"} <= leaves:
        raise ValueError("Pool search needs frozen nominations and journal decisions")


class JournalPoolPolicy(GreedySearchPolicy):
    """One active outer-loop slot, independent of the best measured champion."""

    def prepare_round(self, ctx, round_number):
        count = self.services.config.proposal_count + len(carry_over(self.services.store, round_number - 1))
        return RoundDirective(ctx=ctx, proposal_count=count)

    def allow_subexperiment(self, plan, ctx):
        if plan.kind == "probe":
            return True
        # Read-only historical verification, never a new formal subexperiment.
        store = self.services.store
        return (plan.kind == "formal" and store.get("result:" + plan.experiment_id) is not None
                and store.get("execution_plan:" + plan.experiment_id) == plan.model_dump(mode="json")
                and store.get(f"round:{ctx.round_id}:context") == ctx.model_dump(mode="json"))

    def on_no_proposal(self, ctx, round_number):
        store = self.services.store
        decision = store.get(f"sers:decision:{ctx.round_id}", {})
        if not decision.get("reuse_formal"):
            return None
        # Evolution requires a genuine same-round result. Use a current probe as evidence,
        # without turning an old formal score into a new experiment.
        rows = store.get(f"sers:probes:{ctx.round_id}", {})
        for row in sorted(rows.values(), key=lambda r: r["status"] != "success"):
            raw = store.get("result:" + row["probe"])
            if raw and raw["kind"] == "probe" and raw["round_id"] == ctx.round_id:
                return ExperimentResult.model_validate(raw)
        return None

    def settle_trial(self, ctx, result, round_number):
        store = self.services.store
        decision = store.get(f"sers:decision:{ctx.round_id}")
        if not decision:
            if result.kind == "formal":
                raise ValueError("Formal result lacks a pool decision")
            return
        history = journal(store, round_number - 1)
        prior, selected = history["active"], decision["selected"]
        active = prior
        expected = {"metric": ctx.scenario.metric, "direction": ctx.scenario.direction}
        if decision["objective"] != expected or history["objective"] not in (None, expected):
            raise ValueError("Cannot settle a different formal objective")
        measured = (result.kind == "formal" and result.status == "success" and result.checks_passed
                    and result.disposition == "measured")
        if result.protocol_id != ctx.scenario.protocol_id or result.round_id != ctx.round_id:
            raise ValueError("Settlement requires a current-round result on the same protocol")
        if decision.get("reuse_formal"):
            previous_id = history["candidates"][selected]["formal"]["experiment"]
            if (result.kind != "probe" or previous_id != decision["reuse_formal"]
                    or (selected != prior and previous_id != ctx.champion.experiment_id)):
                raise ValueError("Only the active candidate or current champion can reuse its measurement")
            active = selected
        elif measured:
            actual = journal(store, round_number)["candidates"][selected]
            plan = ExperimentPlan.model_validate(store.get("execution_plan:" + result.experiment_id))
            if (result.experiment_id != "exp-" + ctx.round_id or plan.proposal.proposal_id != selected
                    or result.code_version != actual["code_version"] or not plan.probe_experiment_id
                    or plan.probe_code_version != result.code_version
                    or result.evaluated_code_version != result.code_version
                    or not math.isfinite(result.metrics.get(ctx.scenario.metric, math.nan))):
                raise ValueError("Formal result does not match the selected nomination")
            super().settle_trial(ctx, result, round_number)
            active = selected
        settlement = {"active": active, "retired": [prior] if prior and prior != active else [],
                      "new_formal_measurement": measured, "evidence": result.experiment_id}
        key = f"sers:settlement:{ctx.round_id}"
        if not store.put_once(key, settlement) and store.get(key) != settlement:
            raise ValueError("Pool settlement changed on resume")
        publish_journal(store, ctx)


def publish_journal(store, ctx):
    data = journal(store, ctx.round_id)
    path = ctx.run_dir / "rounds" / ctx.round_id / "experiment-journal.json"
    write_json(path, data)
    return path


class JournalUpdater:
    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        path = publish_journal(self.store, request.ctx)
        return UpdateReceipt(
            after_version=request.ctx.memory_version,
            updates=[
                CapabilityUpdate(
                    target="experiment_journal", version=request.ctx.round_id, artifacts={"report": path}
                )
            ],
        )


"""Training-only short-probe evaluation. Formal scores always use the stock scorer."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import numpy as np
from pydantic import Field

from openrse.contracts import ResearchFeedback, ResultAnalysis
from openrse.execution.interfaces import AnalysisInput, EvaluationInput
from openrse.execution.methods.analysis import EffectAnalysisMethod, HypothesisAnalysisMethod
from openrse.execution.methods.evaluation import FixedProtocolEvaluationMethod
from openrse.methods import MethodServices
from openrse.runtime.workspace import file_digest, source_digest
from openrse.tasks.autorse.provenance import input_fingerprint
from openrse.tasks.autorse.views import build_view
from openrse.workflow import write_json


class ScreenOptions(CheckpointOptions):
    evaluation_users: int = Field(default=256, ge=1, le=1024)


def validate_screen(config, leaves):
    if config.scenario.executor != "local" or config.scenario.source_mode != "source":
        raise ValueError("The sequence screen requires local source execution")


@contextmanager
def training_view(services, scenario):
    """Use the same held-out events as the framework's training projection."""
    manifest = services.adapter.manifest
    data = Path(manifest["input"])
    if input_fingerprint(data) != manifest["data_sha256"]:
        raise ValueError("Task inputs differ from the prepared manifest")
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp) / "input"
        build_view(scenario.adapter, data, view, training=True)
        if not (view / "train_sequences").is_dir():
            raise ValueError("Screening requires projected sequence histories")
        yield view


def scores(logits, labels, histories):
    """NLL before seen-item masking, ranking afterwards. IDs are one-based."""
    if (logits.ndim != 2 or len(labels) != len(logits) or len(histories) != len(labels)
            or not len(labels) or not np.isfinite(logits).all()
            or (labels < 1).any() or (labels > logits.shape[1]).any()):
        raise ValueError("Invalid inner-holdout logits or labels")
    values = logits.astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    nll = np.log(np.exp(values).sum(axis=1)) - values[np.arange(len(labels)), labels - 1]
    for row, seen in zip(values, histories):
        if (seen < 1).any() or (seen > len(row)).any():
            raise ValueError("Invalid item ID")
        row[seen - 1] = -np.inf
        if np.isfinite(row).sum() < 10:
            raise ValueError("Too few unseen items")
    top = np.argsort(-values, axis=1, kind="stable")[:, :10] + 1
    return top, float(nll.mean())


class InnerScreen(FixedProtocolEvaluationMethod):
    probe_evaluation_view = "training_inner_holdout"

    def __call__(self, request: EvaluationInput) -> dict[str, float]:
        if request.plan.kind != "probe":
            return super().__call__(request)
        s, scenario, dest = self.services, request.ctx.scenario, request.artifacts
        settings = s.method_config("evaluate.sers_inner_screen" if
            "evaluate.sers_inner_screen" in s.config.method_configs else "sers_inner_screen", ScreenOptions)
        training = json.loads((dest / "training.json").read_text())
        checkpoint = dest / "checkpoint.pt"
        version = source_digest(request.workspace)
        if (training["kind"] != "probe" or training["executor"] != "local"
                or training["local_runtime"]["python"] != scenario.python
                or training["checkpoint"] != file_digest(checkpoint)
                or training["trained_source_sha256"] != version):
            raise ValueError("Probe source, runtime or checkpoint changed")
        with training_view(s, scenario) as view:
            val = view / "validation"
            ids = np.load(val / "user_ids.npy")[:settings.evaluation_users].copy()
            labels = np.load(val / "target_items.npy")[:len(ids)].astype(np.int64)
            size = json.loads((view / "metadata.json").read_text())["items"]
            for name in ("target_items", "target_timestamps"):
                np.save(val / (name + ".npy"), np.zeros_like(ids))
            np.save(val / "user_ids.npy", ids)
            fingerprint = input_fingerprint(view)
            history = view / "train_sequences"
            path = view.parent / "logits.npz"
            payload = dict(workspace=str(request.workspace), checkpoint=str(checkpoint),
                           seed=scenario.seed, train=str(history), ids=ids.tolist())
            run_observer(s, request, payload, settings, path, "screen")
            if input_fingerprint(view) != fingerprint or source_digest(request.workspace) != version:
                raise ValueError("Probe changed its inputs")
            users, offsets, items = [np.load(history / (k + ".npy"))
                                     for k in ("user_ids", "offsets", "items")]
            index = {u: i for i, u in enumerate(users)}
            histories = [items[offsets[index[u]]:offsets[index[u]+1]] for u in ids]
            with np.load(path) as pred:
                logits = pred["logits"]
                if not np.array_equal(pred["ids"], ids) or logits.shape != (len(ids), size):
                    raise ValueError("Incomplete probe predictions")
                top, nll = scores(logits, labels, histories)
        np.savez(dest / "validation.npz", ids=ids, top=top, logits=logits)
        np.savez(dest / "truth.npz", ids=ids, labels=labels, items=size)
        receipt = {k: training[k] for k in ("source_protocol", "local_runtime", "executor",
                                              "supplementary_hashes")}
        receipt.update(protocol=request.plan.protocol_id, kind="probe",
                       evaluator="sers_inner_screen_cpu", evaluation_view=self.probe_evaluation_view,
                       view_sha256=fingerprint, inference_source_sha256=version,
                       checkpoint=file_digest(checkpoint),
                       predictions=file_digest(dest / "validation.npz"),
                       truth=file_digest(dest / "truth.npz"))
        write_json(dest / "protocol.json", receipt)
        metrics = s.adapter.read_evaluation(dest)
        return {**metrics, "inner_validation_nll": nll}


class ScreenAnalysis:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        if request.plan.kind == "probe":
            return ResultAnalysis(summary="Training-only screening result.", feedback=[
                ResearchFeedback(kind="proxy", summary="No comparison to formal validation.",
                                 evidence=[f"experiment:{request.plan.experiment_id}"],
                                 values={"metrics": request.metrics, "population": "training_inner_holdout"})])
        effect = EffectAnalysisMethod(self.services)(request)
        interpretation = HypothesisAnalysisMethod(self.services)(request)
        return interpretation.model_copy(update={"feedback": effect.feedback + interpretation.feedback})


"""Specialist proposals and full-pool selection with same-round source revalidation."""
import difflib
import json
import math
from dataclasses import replace
import sqlite3
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, create_model

from openrse.contracts import Contract, PlanDetails, ProposalBatch, Selection
from openrse.methods import MethodServices, build_registry
from openrse.runtime.workspace import file_digest
from openrse.proposal.interfaces import GenerateInput, PlanInput, SelectInput, proposal_response
from openrse.proposal.methods.selection import ProbeScreeningSelector, ProbeSelectionError
from openrse.runtime.llm import InvalidPlanOutput
from openrse.workflow import write_json


ROLES = {
    "optimizer": "Change the optimizer or update rule. Keep the supervised objective fixed.",
    "architecture": "Change the model architecture. Keep the supervised objective fixed.",
    "reward": "Use the observed training-event analysis to change target construction or weighting. Preserve the original inference task.",
}
RANKING_KEY = "sers_journal_ranking"
RANKING_STEP = "select_proposal." + RANKING_KEY


class SpecialistPlan:
    """Delegate a tagged proposal to a stock planner using the bound reasoner."""

    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: PlanInput) -> PlanDetails:
        from openrse.proposal.methods.planning import ModelPlanBuilder, TrainingPlanBuilder

        # Use the specialist's tag, including for nominations from earlier rounds.
        marker, sep, _ = request.proposal.change_object.partition("]")
        role = marker[1:]
        if not sep or not marker.startswith("[") or role not in ROLES:
            raise ValueError("Expected a specialist tag on the proposal")
        pid = request.proposal.proposal_id
        parts = pid.split("-")
        if len(parts) == 3 and parts[0].isdigit() and parts[1] != role:
            raise ValueError("Specialist tag conflicts with proposal ID")
        name, builder = (("model_plan", ModelPlanBuilder) if role == "architecture"
                         else ("training_plan", TrainingPlanBuilder))
        # Stock planners read method_requirements from the config. Isolate this one
        # call, preserving the existing harness, ledger, store and frozen probe.
        cfg = self.services.config
        methods = cfg.methods.model_copy(update={"build_plan": name})
        scoped = replace(self.services, config=cfg.model_copy(update={"methods": methods}))
        details = builder(scoped)(request)
        self.services.store.put_once(
            f"sers:planner:{request.ctx.round_id}:{request.kind}:{pid}",
            {"role": role, "planner": name, "proposal_id": pid, "kind": request.kind},
        )
        return details


class ProxyMetric(Contract):
    metric: str = Field(min_length=1, pattern=r"^\S+$")
    direction: Literal["max", "min"]


def default_loss():
    return ProxyMetric(metric="inner_validation_nll", direction="min")


class RankingOptions(Contract):
    """Each specialist may use a different proxy. Null follows the task objective."""
    optimizer: ProxyMetric | None = Field(default_factory=default_loss)
    architecture: ProxyMetric | None = Field(default_factory=default_loss)
    reward: ProxyMetric | None = None

    def resolve(self, scenario):
        objective = ProxyMetric(metric=scenario.metric, direction=scenario.direction)
        proxies = {role: getattr(self, role) or objective for role in ROLES}
        directions = {objective.metric: objective.direction}
        for proxy in proxies.values():
            if directions.setdefault(proxy.metric, proxy.direction) != proxy.direction:
                raise ValueError("Conflicting directions for metric " + proxy.metric)
        return objective, proxies


def ranking_settings(services, scenario):
    key = RANKING_STEP if RANKING_STEP in services.config.method_configs else RANKING_KEY
    return services.method_config(key, RankingOptions).resolve(scenario)


def validate_generation(config, leaves):
    if config.scenario.source_mode != "source" or config.proposal_count < len(ROLES):
        raise ValueError("Allocate at least one source proposal per specialist")


def validate_ranking(config, leaves):
    if config.probe_selection != "implementation" or config.scenario.source_mode != "source":
        raise ValueError("Journal ranking needs measured source implementations")
    if config.search_policy != "sers_journal_pool":
        raise ValueError("Journal ranking requires a pool directive and retention settlement")
    if {RANKING_KEY, RANKING_STEP} <= config.method_configs.keys():
        raise ValueError("Specify ranking options under one key only")
    raw = config.method_configs.get(RANKING_STEP, config.method_configs.get(RANKING_KEY, {}))
    RankingOptions.model_validate(raw).resolve(config.scenario)
    evaluator = paper_registry().resolve("evaluate", config.methods.evaluate).factory
    if getattr(evaluator, "probe_evaluation_view", None) != "training_inner_holdout":
        raise ValueError("Journal ranking requires a training-only probe evaluator")


def check_probe_view(artifacts, protocol, version):
    """Accept an evaluator's training-only scores only with a frozen receipt."""
    path = artifacts.get("files", {}).get("protocol")
    if not path or file_digest(Path(path)) != artifacts.get("hashes", {}).get("protocol"):
        raise ValueError("Missing or changed probe protocol receipt")
    receipt = json.loads(Path(path).read_text())
    if (receipt.get("evaluation_view") != "training_inner_holdout" or receipt.get("kind") != "probe"
            or receipt.get("protocol") != protocol or receipt.get("inference_source_sha256") != version):
        raise ValueError("Probe measurement does not match the training-only contract")


class RewardQuery(Contract):
    question: str = Field(min_length=1)
    sql: str = Field(min_length=6, max_length=2400, description="A single aggregate SELECT over events.")


def query_training_events(data, query):
    """Expose bounded SQL aggregates; use the framework-projected training histories."""
    path = Path(data) / "train_sequences"
    offsets = np.load(path / "offsets.npy")
    items = np.load(path / "items.npy")
    times = np.load(path / "timestamps.npy")
    freq = np.bincount(items)
    rows = []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        events = items[start:stop]
        ts = times[start:stop]
        for i, it in enumerate(events):
            rows.append(
                (len(events), int(freq[it]), i + 1, int(ts[i + 1] - ts[i]) if i + 1 < len(events) else None)
            )
    sql = query.sql.strip().removesuffix(";")
    if not sql or sql.split(maxsplit=1)[0].lower() != "select":
        raise ValueError("Use one aggregate SELECT over the events table")
    db = sqlite3.connect(":memory:")
    try:
        # GROUP BY may otherwise spill to disk even for an in-memory database.
        db.execute("PRAGMA temp_store = MEMORY")
        db.execute(
            "CREATE TABLE events(history_length INTEGER,item_frequency INTEGER,position INTEGER,next_gap INTEGER)"
        )
        db.executemany("INSERT INTO events VALUES (?,?,?,?)", rows)
        aggregates = {"avg", "count", "sum", "min", "max", "total"}
        functions = aggregates | {"abs", "round", "nullif", "coalesce", "iif"}
        seen = set()

        def authorize(action, first, second, database, trigger):
            if action == sqlite3.SQLITE_FUNCTION and second in functions:
                seen.add(second)
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and first == "events"):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        db.execute("PRAGMA query_only = ON")
        db.set_authorizer(authorize)
        deadline = time.monotonic() + 5.0
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 2000)
        db.row_factory = sqlite3.Row
        try:
            cursor = db.execute(sql)
            columns = [c[0] for c in cursor.description]
            result = cursor.fetchmany(33)
        except sqlite3.Error as exc:
            raise ValueError(f"Invalid bounded training aggregate: {exc}") from exc
        if (
            not seen & aggregates
            or not result
            or len(result) > 32
            or len(columns) > 12
            or len(columns) != len(set(columns))
        ):
            raise ValueError("Return 1-32 aggregate rows with 1-12 uniquely named columns")
        return {
            "question": query.question,
            "source": "Projected training histories excluding inner targets",
            "sql": sql,
            "columns": columns,
            "rows": [dict(row) for row in result],
        }
    finally:
        db.close()


class SpecialistProposals:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        ctx = request.ctx
        store = self.services.store
        reasoner = self.services.reasoner
        history = journal(store, int(ctx.round_id) - 1)
        objective, proxies = ranking_settings(self.services, ctx.scenario)
        if history["objective"] not in (None, objective.model_dump()):
            raise ValueError("Start a new run when changing the task objective")
        common = {
            "round": ctx.round_id,
            "goal": ctx.scenario.goal,
            "constraints": request.scope.constraints,
            "experiment_journal": history,
            "formal_metric": objective.metric,
            "formal_direction": objective.direction,
            "layout": self.services.adapter.source_layout(ctx.scenario),
            "editable_files": sorted(self.services.adapter.editable_files(
                ctx.scenario, ctx.champion.artifacts.workspace)),
            "knowledge": request.knowledge.model_dump(mode="json"),
        }
        prior = (carry_over(store, int(ctx.round_id) - 1)
                 if self.services.config.search_policy == "sers_journal_pool" else {})
        fresh_count = request.count - len(prior)
        if fresh_count < len(ROLES):
            raise ValueError("Round directive must reserve a fresh slot per specialist")
        proposals = []
        for index, (role, instruction) in enumerate(ROLES.items()):
            count = (fresh_count + 2 - index) // 3
            payload = {
                **common,
                "specialist": role,
                "scope": instruction,
                "count": count,
                "screening_metric": proxies[role].model_dump(),
                "instructions": "Produce distinct executable source changes; "
                "use action={} for source edits. Describe the mechanism, control and observable checks. "
                "Use historical successes and failures when present. Do not invent measurements.",
            }
            if role == "reward":
                key = f"sers:query:{ctx.round_id}"
                observed = store.get(key)
                if observed is None:
                    query_payload = {
                        **common,
                        "table": "events(history_length, item_frequency, position, next_gap)",
                        "semantics": "One row per visible training event. next_gap is time to the user's next "
                        "visible event or NULL at the end of the observed sequence. It is not long-term retention.",
                        "instructions": "Design one read-only aggregate SELECT (COUNT, AVG, SUM, MIN or MAX) "
                        "to motivate a possible reward or sample weighting change. Return 1-32 aggregate rows "
                        "with uniquely named columns. CASE buckets, WHERE and GROUP BY are supported.",
                    }
                    for attempt in range(2):
                        query = reasoner.complete("plan_reward_analysis", query_payload, RewardQuery)
                        try:
                            with training_view(self.services, ctx.scenario) as view:
                                observed = query_training_events(view, query)
                            break
                        except ValueError as exc:
                            if attempt:
                                raise
                            query_payload["correction"] = str(exc)
                    store.put_once(key, observed)
                payload["query_result"] = observed
                write_json(ctx.run_dir / "rounds" / ctx.round_id / "reward-query.json", observed)
            key = f"sers:nominations:{ctx.round_id}:{role}"
            raw = store.get(key)
            if raw is None:
                batch = reasoner.complete(
                    "generate_proposals", payload, proposal_response(count, source=True)
                )
                raw = []
                for i, proposal in enumerate(batch.proposals, 1):
                    candidate = proposal.model_copy(
                        update={
                            "proposal_id": f"{ctx.round_id}-{role}-{i}",
                            "change_object": f"[{role}] {instruction} {proposal.change_object}",
                        }
                    )
                    raw.append(candidate.model_dump(mode="json"))
                store.put_once(key, raw)
            proposals.extend(raw)
        return ProposalBatch(proposals=[*proposals, *prior.values()])


class SlowDecision(Contract):
    selected: str
    rationale: str = Field(min_length=1)
    historical_evidence: list[str] = Field(
        description="Relevant formal experiment IDs supplied in the journal; empty on cold start."
    )


def rank_candidates(reasoner, history, baseline, objective, proxies):
    if type(baseline) not in (int, float) or not math.isfinite(baseline):
        raise ValueError("Missing or invalid baseline metric: " + objective.metric)
    for row in history["candidates"].values():
        for outcome in row.get("formal_history", []):
            if (outcome["metric"], outcome["direction"]) != (objective.metric, objective.direction):
                raise ValueError("Cannot compare different formal objectives")
    eligible = eligible_candidates(history)
    if not eligible:
        raise ProbeSelectionError(
            "No candidate with a valid specialist measurement",
            [f"result:{r['probe']}" for r in history["candidates"].values()],
        )
    previous = {f["experiment"] for row in history["candidates"].values() for f in row.get("formal_history", [])}
    schema = create_model(
        "SlowLoopDecision",
        __base__=SlowDecision,
        selected=(Literal[tuple(eligible)], ...),
        historical_evidence=(
            (list[Literal[tuple(sorted(previous))]], Field(min_length=1))
            if previous
            else (list[str], Field(max_length=0))
        ),
    )
    ordered = {}
    for row in eligible.values():
        expected = proxies[row["role"]]
        if (row["proxy"]["metric"], row["proxy"]["direction"]) != (expected.metric, expected.direction):
            raise ValueError("Cannot compare different screening metrics within one role")
    for role, spec in proxies.items():
        role_candidates = [name for name, row in eligible.items() if row["role"] == role]
        ordered[role] = sorted(
            role_candidates, key=lambda name: eligible[name]["proxy"]["value"], reverse=spec.direction == "max"
        )
    decision = reasoner.complete(
        "rank_experiment_journal",
        {
            "instructions": "Choose the top ONE candidate for a limited formal slot. "
            f"{'Maximize' if objective.direction == 'max' else 'Minimize'} the formal {objective.metric}. "
            "Compare proxies within their metric and direction only. Use measured historical formal outcomes "
            "including negative transfers to refine the rankings. Select from the ENTIRE eligible pool. "
            "The active candidate can stay, an untested nomination from any round can enter, "
            "and a retired candidate can re-enter. Account for differences in parent and execution. "
            "Cite relevant formal experiment IDs. Explain the trade-off.",
            "formal_objective": objective.model_dump(),
            "baseline_formal_score": baseline,
            "journal": history,
            "proxy_order_within_role": ordered,
            "eligible": list(eligible),
        },
        schema,
    )
    return schema.model_validate(decision.model_dump())


class NoNewFormalTraining(ProbeSelectionError):
    """The controller has no dedicated skip signal. Route to the policy's no-plan hook."""


class JournalRanking(ProbeScreeningSelector):
    def _measure_one(self, request, index, proposal, scored, evidence, measurements):
        try:
            return super()._measure_one(request, index, proposal, scored, evidence, measurements)
        except InvalidPlanOutput:
            # Limit the failure to malformed probe planning. Provider/budget errors still propagate.
            pid = f"probe-{request.ctx.round_id}-{index}"
            if self.services.store.get("execution_plan:" + pid):
                raise
            ref = f"step:{pid}:plan:build_plan"
            measurements[pid] = {"proposal_id": proposal.proposal_id, "status": "planning_failed",
                                 "reason": "invalid structured plan", "reference": ref}
            evidence.append(ref)

    def __call__(self, request: SelectInput) -> Selection:
        store, ctx = self.services.store, request.ctx
        objective, proxies = ranking_settings(self.services, ctx.scenario)
        baseline = store.get("result:baseline")["metrics"].get(objective.metric)
        if type(baseline) not in (int, float) or not math.isfinite(baseline):
            raise ValueError("Missing or invalid baseline metric: " + objective.metric)
        prior = carry_over(store, int(ctx.round_id) - 1)
        batch = {p.proposal_id: p for p in request.proposals.proposals}
        if any(k not in batch or batch[k].model_dump(mode="json") != v for k, v in prior.items()):
            raise ValueError("Missing or modified historical nomination in round directive")
        fresh = [p for k, p in batch.items() if k not in prior]
        if len(fresh) != self.services.config.proposal_count:
            raise ValueError("Unexpected fresh nomination count")
        screening = replace(request, proposals=ProposalBatch(proposals=fresh))
        if store.get(f"sers:probes:{ctx.round_id}") is None:
            try:
                super().__call__(screening)
            except ProbeSelectionError:
                # No fresh survivors need not mean an empty historical pool.
                if not store.get(f"probe_selection:{ctx.round_id}"):
                    raise
        measurements = store.get(f"probe_selection:{ctx.round_id}")["candidates"]
        rows = {}
        for i, proposal in enumerate(fresh):
            pid = f"probe-{ctx.round_id}-{i}"
            evidence_row = measurements.get(pid, {})
            role = proposal.change_object.split("]", 1)[0].lstrip("[")
            if role not in ROLES:
                raise ValueError("Expected a proposal tagged with its specialist role")
            metric, direction = proxies[role].metric, proxies[role].direction
            value = evidence_row.get("metrics", {}).get(metric)
            row = {
                "role": role,
                "hypothesis": proposal.hypothesis,
                "change_object": proposal.change_object,
                "probe": pid,
                "round": ctx.round_id,
                "status": evidence_row.get("status", "not_measured"),
                "code_version": evidence_row.get("code_version"),
                "parent": ctx.champion.experiment_id,
                "execution": evidence_row.get("execution"),
                "measurement_reference": evidence_row.get("reference"),
                "failure": evidence_row.get("reason") or evidence_row.get("error"),
                "proposal_reference": f"sers:nominations:{ctx.round_id}:{role}",
            }
            raw_result = store.get("result:" + pid, {})
            attempts = raw_result.get("attempts", [])
            if attempts:
                row["changed_files"] = sorted(attempts[-1].get("evidence", {}).get("source_changes", {}))
            if row["status"] == "success" and row["code_version"] and evidence_row.get("checks_passed"):
                check_probe_view(evidence_row.get("artifacts", {}), ctx.scenario.protocol_id, row["code_version"])
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError(f"Missing or invalid {role} screening metric: {metric} ({pid})")
                row["proxy"] = {
                    "metric": metric,
                    "direction": direction,
                    "value": value,
                    "population": "training_inner_holdout",
                }
            rows[proposal.proposal_id] = row
        store.put_once(f"sers:probes:{ctx.round_id}", rows)
        history = journal(store, ctx.round_id)
        key = f"sers:decision:{ctx.round_id}"
        decision = store.get(key)
        if decision is None:
            ranked = rank_candidates(
                self.services.reasoner, history, baseline, objective, proxies
            )
            chosen = ranked.selected
            row = history["candidates"][chosen]
            previous = history["active"]
            decision = {
                **ranked.model_dump(),
                "objective": objective.model_dump(),
                "round": ctx.round_id,
                "action": ("retain" if chosen == previous else
                           "reactivate" if row.get("formal") else "promote"),
                "reuse_formal": (row["formal"]["experiment"] if row.get("formal") and
                                 (chosen == previous or row["formal"]["experiment"] == ctx.champion.experiment_id)
                                 else None),
                "origin_round": row["round"],
                "pool": list(eligible_candidates(history)),
                "previous_active": previous,
            }
            store.put_once(key, decision)
        chosen = decision["selected"]
        row = history["candidates"][chosen]
        probe = row["probe"]
        receipt = store.get("probe_selection:" + row["round"])["candidates"][probe]
        if decision["reuse_formal"]:
            verified_origin(self.services, ctx, row, batch[chosen], formal=True)
            publish_journal(store, ctx)
            # This controller has no successful "no new formal plan" return type.
            # Its policy.on_no_proposal hook consumes this explicit retention signal.
            raise NoNewFormalTraining(
                f"SERS {decision['action']} {chosen} using {decision['reuse_formal']}, no new formal training",
                [key])
        if chosen in prior:
            if decision["action"] == "reactivate":
                verified_origin(self.services, ctx, row, batch[chosen], formal=True)
            probe, receipt = review_historical(self.services, screening, row, batch[chosen], receipt)
        publish_journal(store, ctx)
        return Selection(
            proposal_id=chosen,
            rationale=decision["rationale"],
            probe_experiment_id=probe,
            probe_code_version=receipt["code_version"],
            probe_evidence={"experiment_id": probe, **receipt},
        )

def review_historical(services, request, row, proposal, receipt):
    """Re-measure only the selected historical source on today's parent and budget."""
    from openrse.runtime.budget import BudgetExceeded, child_budget, completion_groups
    from openrse.runtime.research_context import execution_evidence
    from openrse.execution.interfaces import FrameworkFailure

    ctx, store = request.ctx, services.store
    origin, measured = verified_origin(services, ctx, row, proposal)
    if (receipt["proposal_id"] != proposal.proposal_id or receipt["code_version"] != row["code_version"]
            or receipt["execution"] != row["execution"]):
        raise ValueError("Historical probe receipt changed")

    def editable(root):
        files = services.adapter.editable_files(ctx.scenario, root)
        contents = {}
        for name, path in files.items():
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Editable file outside candidate workspace")
            contents[name] = path.read_bytes()
        return contents

    before = editable(ctx.champion.artifacts.workspace)
    after = editable(measured.artifacts.workspace)
    patch = []
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) == after.get(name):
            continue
        patch.extend(difflib.unified_diff(
            before.get(name, b"").decode().splitlines(True), after.get(name, b"").decode().splitlines(True),
            fromfile="a/" + name if name in before else "/dev/null",
            tofile="b/" + name if name in after else "/dev/null"))
    pid = f"probe-{ctx.round_id}-review"
    task = (origin.details.implementation_task + "\nReplay the following measured candidate exactly. "
            "The diff is against the current parent. Preserve all frozen checks and execution settings. "
            "Do not introduce any other edits.\n" + "".join(patch))
    plan = origin.model_copy(update={
        "experiment_id": pid, "round_id": ctx.round_id, "parent_id": ctx.champion.experiment_id,
        "details": origin.details.model_copy(update={"implementation_task": task})})
    settings = execution_evidence(services, ctx, plan)["candidate_execution"]
    if settings != receipt["execution"]:
        raise ValueError("Historical candidate research settings changed")
    budget = services.config.budget
    reserve = budget.formal_reserve_calls + len(completion_groups(
        services.config, request, purpose="screening")) * min(services.config.agent_step_limit, budget.min_agent_calls)
    with child_budget(getattr(services.runner, "ledger", None), f"screening:{ctx.round_id}",
                      max_calls=budget.probe_max_calls, reserve_calls=reserve):
        result = services.run_experiment(plan, ctx)
    if result.disposition in {"budget_exhausted", "cancelled"}:
        raise BudgetExceeded(result.error or result.disposition,
                             scope="cancelled" if result.disposition == "cancelled" else "task")
    if result.disposition == "framework_error":
        raise FrameworkFailure({"message": "Historical recheck failed", "result": "result:" + pid})
    matches = (result.kind == "probe" and result.round_id == ctx.round_id and result.experiment_id == pid
               and result.protocol_id == ctx.scenario.protocol_id and result.disposition == "measured"
               and result.status == "success" and result.checks_passed
               and result.parent_code_version == ctx.champion.code_version
               and result.evaluated_code_version == result.code_version == row["code_version"]
               and math.isfinite(result.metrics.get(row["proxy"]["metric"], math.nan)))
    if matches:
        check_probe_view(result.artifacts.model_dump(mode="json"), ctx.scenario.protocol_id, result.code_version)
    review = {"origin": origin.experiment_id, "probe": pid, "parent": plan.parent_id,
              "same_candidate_verified": matches, "metrics": result.metrics, "code_version": result.code_version}
    key = f"sers:review:{ctx.round_id}"
    if not store.put_once(key, review) and store.get(key) != review:
        raise ValueError("Historical recheck changed on resume")
    if not matches:
        publish_journal(store, ctx)
        raise ProbeSelectionError("Recheck did not reproduce historical source and measurement", ["result:" + pid])
    checks = result.attempts[-1].evidence if result.attempts else {}
    return pid, {"proposal_id": proposal.proposal_id, "checked_origin": origin.experiment_id,
        "reference": "result:" + pid, "status": result.status, "checks_passed": True,
        "metrics": result.metrics, "execution": settings, "code_version": result.code_version,
        "artifacts": result.artifacts.model_dump(mode="json"),
        "observations": [f.model_dump(mode="json") for f in result.analysis.feedback] if result.analysis else [],
        "intent_checks": checks.get("implementation", {}).get("intent_checks", []),
        "mechanism_checks": checks.get("training", {}).get("mechanism_checks", []),
        "observation_issues": checks.get("observation_issues", {})}


# Execution hints are opt-in for this paper; shared framework prompts stay unchanged.
class _PaperRunner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, task):
        if task.role == "repo_analyzer":
            task = task.model_copy(update={"context": {
                **task.context,
                "implementation_phase": "Pre-implementation: inspect whether the planned change can be made. "
                    "An unchanged checkout or absent proposed behavior is expected; the next step implements it. "
                    "Report a blocker only when the plan cannot be implemented under its frozen constraints.",
            }})
        return self.delegate.run(task)


class _PaperCheckReasoner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def complete(self, task, payload, response_type):
        if task in {"resolve_intent_check", "repair_intent_check",
                    "resolve_mechanism_check", "repair_mechanism_check"}:
            import inspect
            from openrse.execution.check_runner import execution_record
            payload = {**payload, "checker_runtime_interface": {
                "argv1": "Read packet=json.load(open(sys.argv[1])). Candidate, parent and check_helper "
                    "are top-level keys; inputs exists only in the design-time request.",
                "execution_record": "check_helper.execution_record" + str(inspect.signature(execution_record)),
                "measurement": "For subprocesses pass CompletedProcess or the caught exception to execution_record. "
                    "For in-process measurements execute the function first; only after success append "
                    "{'name': measurement_name, 'role': 'measurement', 'completed': True, 'timed_out': False, "
                    "'returncode': None, 'exception_type': None}. Record caught exceptions with execution_record. "
                    "Never pass None as a process result; check_helper has no observe_call helper.",
            }}
        return self.delegate.complete(task, payload, response_type)


def _register_execution_hints(registry):
    from dataclasses import replace
    for harness, capability in (("mini_swe", "code"), ("mini_swe", "reason"), ("direct_llm", "reason")):
        base = registry.harnesses.factories[harness, capability][1]
        def configured(services, request, method, base=base):
            bound = base(services, request, method)
            return replace(bound, runner=_PaperRunner(bound.runner),
                           reasoner=_PaperCheckReasoner(bound.reasoner))
        registry.harnesses.register("sers_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register_policy("sers_journal_pool", JournalPoolPolicy, validator=validate_pool,
                             description="Carry full nominations and settle one active slot before reflection.")
    registry.register("apply_update", "sers_journal", JournalUpdater, capability="program",
                      description="Archive proxy scores, promotion reasons and formal results.")
    registry.register("evaluate", "sers_inner_screen", InnerScreen, capability="program",
                      config_type=ScreenOptions, validator=validate_screen,
                      description="Screen on held-out training events. Use the fixed protocol for formal trials.")
    registry.register("analyze_result", "sers_screen_analysis", ScreenAnalysis,
                      capability="reason", budget_group="feedback",
                      description="Separate probe evidence from formal effect and hypothesis analysis.")
    registry.register("build_plan", "sers_specialist_plan", SpecialistPlan, capability="reason",
                      description="Use the model or training planner for the tagged specialist.")
    registry.register("generate_proposals", "sers_specialists", SpecialistProposals, version="3",
                      capability="reason", validator=validate_generation,
                      description="Nominate optimizer, architecture and objective changes with journal evidence.")
    registry.register("select_proposal", "sers_journal_ranking", JournalRanking, version="3", config_type=RankingOptions,
                      capability="reason", validator=validate_ranking,
                      description="Rank the full journal and revalidate historical promotions.")


def paper_registry():
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'run_root': '../../runs',
 'proposal_count': 3,
 'probe_selection': 'implementation',
 'scenario': {'task_id': 'hstu-sers',
              'adapter': 'hstu',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'source_mode': 'source',
              'goal': 'Improve the configured full-catalog Beauty validation metric through optimizer, '
                      'architecture and reward specialists informed by the experiment journal.',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'seed': 2024,
              'command_timeout': 43200,
              'probe_execution': {'max_epochs': 1, 'training_user_limit': 2048},
              'constraints': ['Keep the formal Beauty evaluator, validation population and seed fixed.',
                              'Keep the model compatible with HSTU checkpoint loading, query and '
                              'score_hidden.',
                              'Screen on held-out training events. Reserve formal validation for '
                              'promoted implementations.']},
 'search_policy': 'sers_journal_pool',
 'method_configs': {'sers_journal_ranking': {'optimizer': {'metric': 'inner_validation_nll',
                                                           'direction': 'min'},
                                             'architecture': {'metric': 'inner_validation_nll',
                                                              'direction': 'min'},
                                             'reward': None},
                    'sers_inner_screen': {'model_factory': 'model:HSTUModel',
                                          'pad_batch': 'common:padded_batch',
                                          'evaluation_users': 256}},
 'methods': {'resolve_scope': 'constrained',
             'retrieve_knowledge': ['task_diagnostics', 'historical_experience'],
             'generate_proposals': 'sers_specialists',
             'select_proposal': 'sers_journal_ranking',
             'build_plan': 'sers_specialist_plan',
             'implement_and_check': 'intent_verification',
             'run_training': 'mechanism_verification',
             'evaluate': 'sers_inner_screen',
             'analyze_result': 'sers_screen_analysis',
             'select_evidence': ['result_feedback', 'process_feedback'],
             'distill_experience': 'facts_only',
             'apply_update': ['context_memory', 'sers_journal']},
 'harnesses': {'retrieve_knowledge.task_diagnostics': 'mini_swe',
               'generate_proposals.sers_specialists': 'direct_llm',
               'select_proposal.sers_journal_ranking': 'direct_llm',
               'build_plan.sers_specialist_plan': 'direct_llm',
               'analyze_repository.default': 'mini_swe',
               'implement_and_check.intent_verification': 'mini_swe',
               'run_training.mechanism_verification': 'mini_swe',
               'analyze_result.sers_screen_analysis': 'direct_llm'},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 16384,
           'timeout_seconds': 180},
 'budget': {'max_rounds': 2, 'wall_time_seconds': 172800}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "sers_" + _harness


def main():
    """Start this paper method using its embedded TASK configuration."""
    import argparse
    import copy
    import json
    import os
    from pathlib import Path
    from uuid import uuid4
    from openrse.config import _resolve_task
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.tasks.autorse.prepare import task_interpreter

    parser = argparse.ArgumentParser(description=TASK["scenario"]["goal"])
    parser.add_argument("--check", action="store_true", help="Validate method configuration without training")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model", default=os.environ.get("OPENRSE_MODEL"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = _resolve_task(copy.deepcopy(TASK), root / "configs" / "tasks")
    config.scenario.python = task_interpreter(root, config.scenario.python)
    if args.model:
        config.model.model_name = args.model
    registry = paper_registry()
    selected = registry.selected(config)
    if args.check:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return
    run_dir = args.run_dir or config.run_root / (config.scenario.task_id + "-" + uuid4().hex[:8])
    report = ResearchOrchestrator(config, run_dir, registry=registry).run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("controller_status") == "partial":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
