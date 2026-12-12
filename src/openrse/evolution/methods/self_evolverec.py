"""Versioned recommender/diagnostic pairs and traceable parent selection."""
import hashlib
import json
import math
import random
from pathlib import Path

from typing import Literal

from pydantic import Field, model_validator

from openrse.contracts import CapabilityUpdate, ExperimentResult, ResearchContext, UpdateReceipt
from openrse.runtime.workspace import file_digest, source_digest
from openrse.workflow import write_json
from openrse.execution.methods.self_evolverec_metrics import program
from openrse.evolution.interfaces import UpdateInput
from openrse.execution.methods.sequence_checkpoint import CheckpointOptions
from openrse.methods import MethodServices, RoundDirective
from openrse.orchestrator import GreedySearchPolicy


class PairOptions(CheckpointOptions):
    parent_policy: Literal["paper", "latest", "sample"] = "paper"
    max_planned_files: int = Field(default=1, ge=1, strict=True)
    diagnostic_users: int = Field(default=96, ge=1, le=512)
    simulator_users: int = Field(default=12, ge=1, le=96)
    metadata: Path | None = None
    online_retrieval: bool = True

    @model_validator(mode="after")
    def check_sample(self):
        if self.simulator_users > self.diagnostic_users:
            raise ValueError("SIM sample must be a subset of the diagnostic sample")
        if self.metadata and (not self.metadata.is_absolute() or not self.metadata.is_file()):
            raise ValueError("Supply an absolute path to a training-aligned metadata file")
        return self


def options(services):
    key = "evaluate.self_evolverec_diagnostic_evaluation"
    return services.method_config(key if key in services.config.method_configs else "self_evolverec", PairOptions)


def validate_pairs(config, leaves):
    if config.scenario.source_mode != "source" or config.scenario.executor != "local":
        raise ValueError("Checkpoint pairs require local source execution")
    required = {"analyze_result.self_evolverec_sim", "analyze_result.self_evolverec_diag",
                "evaluate.self_evolverec_diagnostic_evaluation", "apply_update.self_evolverec_pair_archive"}
    if not required <= leaves:
        raise ValueError("Parent selection needs archived complete checkpoint, SIM and DIAG records")
    ordered = config.methods.analyze_result
    if isinstance(ordered, list) and ordered.index("self_evolverec_sim") > ordered.index("self_evolverec_diag"):
        raise ValueError("SIM must precede DIAG")


def validate_input(config, leaves):
    validate_pairs(config, leaves)
    if {"self_evolverec", "evaluate.self_evolverec_diagnostic_evaluation"} <= config.method_configs.keys():
        raise ValueError("Specify paired diagnostic options under one key only")


class PairSearchPolicy(GreedySearchPolicy):
    """A research parent may be worse than the global champion."""

    def prepare_round(self, ctx: ResearchContext, round_number: int) -> RoundDirective:
        parent = choose_parent(self.services, ctx.round_id)
        return RoundDirective(ctx=ctx.model_copy(update={"champion": ExperimentResult.model_validate(parent)}))

    def settle_trial(self, ctx: ResearchContext, result: ExperimentResult, round_number: int) -> None:
        # Always settle first. Missing, failed, or delayed archive publication cannot undo promotion.
        super().settle_trial(ctx, result, round_number)
        self.services.store.put_once("self_evolverec:settled:" + result.experiment_id, {
            "status": result.status, "code": result.code_version, "parent": ctx.champion.experiment_id,
        })



def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def record_key(store, path):
    return "ser:" + path.resolve().relative_to(store.run_dir.resolve()).as_posix()


def publish(store, path, value):
    key = record_key(store, path)
    if store.get(key) is None:
        write_json(path, value)
        store.put_once(key, file_digest(path))
    if read(store, path) != value:
        raise ValueError("Conflicting Self-EvolveRec record " + key)


def read(store, path):
    if store.get(record_key(store, path)) != file_digest(path):
        raise ValueError("Unbound or modified Self-EvolveRec record " + path.name)
    return json.loads(path.read_text(encoding="utf-8"))


def directory(result):
    return Path(result["artifacts"]["workspace"]).parent / "self_evolverec"


def load_pair(store, experiment):
    result = store.get("result:" + experiment)
    if not result or result["status"] != "success" or result["analysis_status"] != "complete":
        raise ValueError("Missing complete model/feedback pair: " + experiment)
    d = directory(result)
    tool = read(store, d / "tool.json")
    sim = read(store, d / "sim.json")
    diag = read(store, d / "diag.json")
    code = result["code_version"]
    checkpoint = result["artifacts"]["hashes"]["checkpoint"]
    if (tool["model"] != code or tool["experiment"] != experiment
            or source_digest(Path(result["artifacts"]["workspace"])) != code
            or file_digest(Path(result["artifacts"]["files"]["checkpoint"])) != checkpoint
            or (d / "diagnostics.py").read_text() != program(tool["metrics"])
            or file_digest(d / "observations.json") != store.get(record_key(store, d / "observations.json"))
            or diag["checkpoint"] != checkpoint or diag["tool_version"] != digest(tool)
            or diag["sim"] != digest(sim)):
        raise ValueError("Model, checkpoint or feedback lineage changed for " + experiment)
    if store.get("self_evolverec:pair:" + experiment, digest(tool)) != digest(tool):
        raise ValueError("Published diagnostic version changed")
    return result, tool, sim, diag


def diagnostic_update(result, tool):
    """One immutable capability per parent, so older sampled parents remain addressable."""
    root = directory(result)
    return CapabilityUpdate(
        target="self_evolverec.diagnostics." + result["experiment_id"], version=digest(tool),
        artifacts={"definitions": root / "tool.json", "measurements": root / "diag.json"},
    )


def inherited_diagnostics(store, ctx, experiment):
    """Consume definitions published by ApplyUpdateStep in the frozen round context."""
    if not ctx.champion or ctx.champion.experiment_id != experiment:
        raise ValueError("Diagnostic parent differs from the selected research parent")
    parent, tool, sim, diag = load_pair(store, experiment)
    expected = diagnostic_update(parent, tool)
    if (parent["protocol_id"] != ctx.scenario.protocol_id or int(parent["round_id"]) >= int(ctx.round_id)
            or parent["code_version"] != ctx.champion.code_version
            or diag["checkpoint"] != ctx.champion.artifacts.hashes["checkpoint"]):
        raise ValueError("Diagnostic parent protocol, round, source or checkpoint changed")
    # Baseline analysis runs before there is any evolution step.
    if parent["kind"] == "baseline" and experiment == "baseline":
        target = "baseline"
    else:
        capability = ctx.capabilities.get(expected.target)
        if (capability != expected or store.get("self_evolverec:pair:" + experiment) != expected.version):
            raise ValueError("Missing or mismatched published diagnostic capability for " + experiment)
        target = capability.target
        tool = read(store, capability.artifacts["definitions"])
        diag = read(store, capability.artifacts["measurements"])
        if digest(tool) != capability.version or diag["tool_version"] != capability.version:
            raise ValueError("Diagnostic capability version changed")
    source = {"parent": experiment, "target": target, "version": expected.version,
              "report_sha256": digest(diag), "model": parent["code_version"],
              "checkpoint": diag["checkpoint"], "focus": diag["focus"]}
    return parent, tool, sim, diag, source


def population(store, round_number):
    members = ["baseline"]
    for n in range(1, round_number):
        experiment = store.get(f"round:{n:03d}:active_plan")
        if experiment and store.get("self_evolverec:pair:" + experiment):
            result = store.get("result:" + experiment)
            if result and result["status"] == "success" and result["analysis_status"] == "complete":
                members.append(experiment)
    return members


def sample_archived_parent(history, seed, round_number):
    """Replay author-style island and elite sampling with a local RNG for resumability.

    history maps completed round numbers to (pair ID, higher-is-better score).
    Migrants reference the intact original pair. Nothing is removed from RunStore.
    Reference: Sein-Kim/self_evolverec @ edeff012, database2.py and config_baseline.
    """
    if round_number < 1 or 0 not in history:
        raise ValueError("Parent sampling requires a baseline and a positive round number")
    rng = random.Random(seed)
    # Each entry stores (original pair, normalized score, home island).
    entries = {"baseline": (*history[0], 0)}
    islands = [set(["baseline"]), set(), set()]
    elite = ["baseline"]
    generations = [0, 0, 0]
    last_migration = 0
    capacity, elite_size = 25, 5
    score = lambda key: entries[key][1]
    for n in range(1, round_number + 1):
        island = ((n - 1) // (capacity // len(islands))) % len(islands)
        draw = rng.random()
        if draw < 0.2:
            branch = "island"
            if not islands[island]:
                best = max(entries, key=score)
                islands[island].add(best)
                entries[best] = (*entries[best][:2], island)
            pool = [k for k in entries if k in islands[island]]
        elif draw < 0.9:
            branch = "elite"
            pool = [k for k in elite if entries[k][2] == island] or list(elite)
        else:
            branch = "global"
            pool = list(entries)
        pick = rng.choice(pool)
        if n == round_number:
            return entries[pick][0], {
                "seed": seed, "branch": branch, "draw": draw, "island": island,
                "selected_entry": pick, "pool": {k: entries[k][0] for k in pool},
                "elite": list(elite), "generations": generations,
                "last_migration_generation": last_migration,
            }
        if n not in history:
            continue
        name, value = history[n]
        if name in entries:
            raise ValueError("Duplicate archived experiment ID")
        entries[name] = (name, value, island)
        islands[island].add(name)
        if len(elite) < elite_size:
            elite.append(name)
        elif value > score(min(elite, key=score)):
            elite.remove(min(elite, key=score))
            elite.append(name)
        if len(entries) > capacity:
            best = max(entries, key=score)
            ranked = sorted((k for k in entries if k != best), key=score)
            for key in ranked[:len(entries) - capacity]:
                for group in islands:
                    group.discard(key)
                if key in elite:
                    elite.remove(key)
                del entries[key]
        generations[island] += 1
        if max(generations) - last_migration >= 5:
            # Visit islands in order, as in the author's ring migration.
            for origin, group in enumerate(islands):
                ranked = sorted((k for k in entries if k in group), key=score, reverse=True)
                for key in ranked[:max(1, int(len(ranked) * 0.1))]:
                    for dest in ((origin + 1) % len(islands), (origin - 1) % len(islands)):
                        alias = f"{key}_migrant_{dest}"
                        entries[alias] = (*entries[key][:2], dest)
                        islands[dest].add(alias)
            last_migration = max(generations)


def choose_parent(services, round_id):
    store, config = services.store, services.config
    members = population(store, int(round_id))
    policy = options(services).parent_policy
    if policy == "paper":
        history = {}
        metric = config.scenario.metric
        for name in members:
            result = store.get("result:" + name)
            if not result or result.get("status") != "success" or result.get("analysis_status") != "complete":
                raise ValueError("No usable feedback pair for " + name)
            value = result["metrics"].get(metric)
            if value is None or not math.isfinite(value):
                raise ValueError("Missing or invalid formal score for " + name)
            index = 0 if name == "baseline" else int(result["round_id"])
            if index in history or not 0 <= index < int(round_id):
                raise ValueError("Inconsistent archived parent chronology")
            history[index] = (name, value if config.scenario.direction == "max" else -value)
        chosen, receipt = sample_archived_parent(history, config.scenario.seed, int(round_id))
        receipt.update(metric=metric, direction=config.scenario.direction)
        return bind_parent(store, round_id, chosen, policy, members, receipt)
    chosen = members[-1]
    if policy == "sample":
        rng = random.Random(config.scenario.seed + int(round_id))
        chosen = rng.choice(members)
    return bind_parent(store, round_id, chosen, policy, members)


def bind_parent(store, round_id, chosen, policy, members, sampling=None):
    pair = load_pair(store, chosen)
    record = {"parent": chosen, "policy": policy, "inspirations": [k for k in members if k != chosen],
              "model": pair[0]["code_version"], "tool_version": digest(pair[1])}
    if sampling is not None:
        record["sampling"] = sampling
    publish(store, store.run_dir / "rounds" / round_id / "parent.json", record)
    return pair[0]


class PairArchive:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        store = self.services.store
        ctx, experiment = request.ctx, request.result.experiment_id
        base = ctx.run_dir / "rounds" / ctx.round_id
        if request.result.status != "success" or request.result.analysis_status != "complete":
            return UpdateReceipt(after_version=store.get("memory_version", 0), updates=[])
        record = read(store, base / "parent.json")
        dev = read(store, base / "development.json")
        parent, previous, _, prior_diag, source = inherited_diagnostics(store, ctx, record["parent"])
        result, tool, sim, diag = load_pair(store, experiment)
        plan = store.get("execution_plan:" + experiment)
        group = dev["decision"]["evidence_group"]
        measured = prior_diag["measurements"][prior_diag["focus"]].get(group)
        if (not measured or dev["feedback"]["measured"].get(group) != measured
                or dev["feedback"]["diagnosis_source"] != source
                or diag["diagnosis_source"] != source or tool["diagnosis_source"] != source
                or digest(read(store, base / "retrieval.json")) != dev["retrieval_sha256"]
                or record["parent"] != plan["parent_id"] or dev["parent"] != record["parent"]
                or dev["proposal"] != plan["proposal"] or dev["diagnostic"] != prior_diag["focus"]
                or tool["development"] != digest(dev) or tool["parent_tool"] != digest(previous)
                or parent["code_version"] == result["code_version"]
                or program(previous["metrics"]) == program(tool["metrics"])
                or not tool["linked_hunks"] or diag["focus"] not in tool["added"]):
            raise ValueError("Incomplete feedback → proposal → model edit → new measurement chain")
        trace = {
            "experiment": experiment, "parent": record["parent"], "profile": sim["profile"],
            "alignment_judgment": tool["scan"]["alignment"],
            "diagnosis_source": source, "cited_group": group, "cited_measurement": measured,
            "inherited_metrics": diag["inherited_metrics"],
            "parent_sim": dev["feedback"]["sim"],
            "parent_tool": digest(previous), "parent_finding": prior_diag["focus"],
            "parent_measurement": prior_diag["measurements"][prior_diag["focus"]],
            "development": str(base / "development.json"), "reason": dev["decision"]["rationale"],
            "changed_hunks": tool["linked_hunks"], "model": result["code_version"],
            "diagnostic_version": digest(tool), "diagnostic_path": str(directory(result)),
            "new_metrics": tool["added"], "formal_metrics": result["metrics"],
            "evidence_type": "Observed trace of agent decisions and code changes, not a causal ablation",
        }
        if "planned_files" in tool:
            trace.update(planned_files=tool["planned_files"], scanned_files=tool["scanned_files"])
        path = base / "feedback_trace.json"
        publish(store, path, trace)
        store.put_once("self_evolverec:pair:" + experiment, digest(tool))
        return UpdateReceipt(after_version=store.get("memory_version", 0), updates=[
            CapabilityUpdate(target="self_evolverec", version=digest(tool), artifacts={"trace": path}),
            diagnostic_update(result, tool)])


def trace_summary(store, config):
    """Audit pair lineage separately from recommendation accuracy and causal claims."""
    entries = []
    for experiment in population(store, config.budget.max_rounds + 1)[1:]:
        result, tool, _, diag = load_pair(store, experiment)
        base = store.run_dir / "rounds" / result["round_id"]
        trace = read(store, base / "feedback_trace.json")
        development = read(store, base / "development.json")
        parent, parent_tool, _, parent_diag = load_pair(store, trace["parent"])
        if (digest(read(store, base / "retrieval.json")) != development["retrieval_sha256"]
                or digest(development) != tool["development"]
                or digest(parent_tool) != tool["parent_tool"]
                or diag["diagnosis_source"] != trace["diagnosis_source"]
                or trace["diagnosis_source"]["version"] != digest(parent_tool)
                or trace["cited_measurement"] != parent_diag["measurements"][trace["parent_finding"]][trace["cited_group"]]
                or parent_diag["focus"] != trace["parent_finding"]
                or digest(tool) != trace["diagnostic_version"]):
            raise ValueError("Self-EvolveRec archive linkage changed")
        entries.append({"parent": parent["experiment_id"], "child": experiment,
                        "used_finding": parent_diag["focus"], "new_finding": diag["focus"],
                        "agent_judgment": trace["alignment_judgment"],
                        "record": str(base / "feedback_trace.json")})
    chained = any(e["parent"] != "baseline" for e in entries)
    return {"pairs": entries, "used_evolved_parent": chained,
            "complete": len(entries) == config.budget.max_rounds
                and all(e["agent_judgment"] == "aligned" for e in entries)
                and (config.budget.max_rounds == 1 or chained)}
