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
