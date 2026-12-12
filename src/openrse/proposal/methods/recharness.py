"""Thompson-routed proposals, grouped formal selection and deterministic search policy."""
from dataclasses import replace
import math
import random
from pydantic import Field, model_validator
from openrse.contracts import Contract, ExperimentPlan, ExperimentResult, ProposalBatch, ScopeSpec, Selection
from openrse.methods import MethodServices, RoundDirective, build_registry
from openrse.proposal.interfaces import GenerateInput, PlanInput, SelectInput
from openrse.proposal.methods.generation import EvidenceReasoningGenerator
from openrse.proposal.steps import BuildPlanStep
from openrse.runtime.budget import BudgetExceeded
from openrse.workflow import write_json


class EditArm(Contract):
    arm_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    instruction: str = Field(min_length=1)
    domain: str = Field(default="training", pattern="^(training|model)$")
    jump: bool = False


class RecHarnessConfig(Contract):
    arms: list[EditArm] = Field(default_factory=lambda: [
        EditArm(arm_id="optimization", instruction="Improve optimizer or learning-rate scheduling."),
        EditArm(arm_id="regularization", instruction="Improve training regularization without changing model structure."),
    ], min_length=2)
    stagnation_window: int = Field(default=2, ge=1)
    stagnation_threshold: float = Field(default=0, ge=0)
    retune_rounds: int = Field(default=1, ge=1)
    jump_margin: float = Field(default=1e-5, ge=0)

    @model_validator(mode="after")
    def distinct_arms(self):
        if len({a.arm_id for a in self.arms}) != len(self.arms):
            raise ValueError("Arm IDs must be unique")
        if sum(a.jump for a in self.arms) > 1:
            raise ValueError("Only one provisional structural branch is supported")
        if any(a.jump and a.domain != "model" for a in self.arms):
            raise ValueError("Structural jump arms require the model domain")
        return self


def validate_group_contract(config, leaves):
    required = {"generate_proposals.recharness_routed", "select_proposal.recharness_group"}
    if config.search_policy != "recharness" or not required <= leaves:
        raise ValueError("Grouped formal trials need routed proposals and the recharness SearchPolicy")
    if config.scenario.source_mode != "source" or config.proposal_count < 2:
        raise ValueError("Grouped trials require source mode and at least two candidates")
    settings = RecHarnessConfig.model_validate(config.method_configs.get("recharness", {}))
    for name in required:
        effective = RecHarnessConfig.model_validate(config.method_configs.get(name, settings.model_dump()))
        if effective != settings:
            raise ValueError("Routing, group selection and policy must share the same routing configuration")
    if sum(not a.jump for a in settings.arms) < config.proposal_count:
        raise ValueError("Not enough distinct local directions for the candidate group")
    if config.methods.build_plan == "training_plan" and any(a.domain == "model" for a in settings.arms):
        raise ValueError("Model directions cannot use training_plan; select model_plan or remove them")


def settings_for(services, method):
    key = method if method in services.config.method_configs else "recharness"
    return services.method_config(key, RecHarnessConfig)



def utility(result, scenario):
    value = result.metrics[scenario.metric]
    return value if scenario.direction == "max" else -value


def valid(result, ctx):
    value = result.metrics.get(ctx.scenario.metric)
    return (result.kind == "formal" and result.status == "success" and result.checks_passed
            and result.protocol_id == ctx.scenario.protocol_id
            and value is not None and math.isfinite(value)
            and result.parent_code_version == ctx.champion.code_version)


def initial_state(ctx):
    return {"posteriors": {}, "score_history": [utility(ctx.champion, ctx.scenario)],
            "processed_groups": [], "pending": None, "skill": [], "jump_decisions": []}


STATE = "recharness:state"


def available_arms(config, state, round_number, settings: RecHarnessConfig):
    history = state["score_history"]
    window = settings.stagnation_window
    stagnant = (len(history) > window and
                (history[-1] - history[-1-window]) / window <= settings.stagnation_threshold)
    room = config.budget.max_rounds - round_number >= settings.retune_rounds
    jump_open = stagnant and room and not state["pending"]
    return [arm for arm in settings.arms if not arm.jump or jump_open], jump_open


def route(config, state, round_id, settings: RecHarnessConfig):
    arms, jump_open = available_arms(config, state, int(round_id), settings)
    rng = random.Random(f"{config.scenario.seed}:recharness:{round_id}")
    samples = {arm.arm_id: rng.betavariate(*state["posteriors"].get(arm.arm_id, [1., 1.]))
               for arm in arms}
    chosen = sorted(arms, key=lambda arm: (-samples[arm.arm_id], arm.arm_id))[:config.proposal_count]
    return {"arms": [arm.arm_id for arm in chosen], "samples": samples,
            "jump_open": jump_open, "retuning": bool(state["pending"])}


def arm_scope(ctx, arm):
    return ScopeSpec(task_id=ctx.scenario.task_id, constraints=[*ctx.scenario.constraints,
        f"The bandit selected arm {arm.arm_id}: {arm.instruction} "
        "Generate and implement only this direction. Do not substitute another arm. "
        "Use one testable hypothesis and preserve the fixed data and validation protocol."])


class RoutedGenerator(EvidenceReasoningGenerator):
    def __init__(self, services: MethodServices):
        super().__init__(services)

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        ctx, store = request.ctx, self.services.store
        state = store.get(STATE) or initial_state(ctx)
        config = self.services.config.model_copy(update={"proposal_count": request.count})
        settings = settings_for(self.services, "generate_proposals.recharness_routed")
        decision = route(config, state, ctx.round_id, settings)
        decision.update(parent=ctx.champion.experiment_id, parent_code=ctx.champion.code_version)
        key = f"recharness:route:{ctx.round_id}"
        store.put_once(key, decision)
        if store.get(key) != decision:
            raise ValueError("Routing changed within a frozen round")
        arms = {a.arm_id: a for a in settings.arms}
        proposals = []
        for arm_id in decision["arms"]:
            scope = arm_scope(ctx, arms[arm_id])
            scope.constraints.extend(request.scope.constraints)
            scope.constraints.append("Measured experiment skill: " + str(state["skill"][-8:]))
            proposal = super().__call__(replace(request, count=1, scope=scope)).proposals[0]
            proposal = proposal.model_copy(update={"proposal_id": f"rh-{ctx.round_id}-{arm_id}"})
            store.put_once("recharness:proposal:" + proposal.proposal_id, {
                "proposal": proposal.model_dump(mode="json"), "arm_id": arm_id, "jump": arms[arm_id].jump})
            proposals.append(proposal)
        return ProposalBatch(proposals=proposals)


class GroupSelector:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: SelectInput) -> Selection:
        ctx, store = request.ctx, self.services.store
        decision = store.get(f"recharness:route:{ctx.round_id}")
        if not decision or len(request.proposals.proposals) != len(decision["arms"]):
            raise ValueError("Selection requires the complete routed proposal group")
        if [p.proposal_id for p in request.proposals.proposals] != [f"rh-{ctx.round_id}-{a}" for a in decision["arms"]]:
            raise ValueError("Group proposals differ from the frozen routing")
        arms = {a.arm_id: a for a in settings_for(self.services, "select_proposal.recharness_group").arms}
        planner = BuildPlanStep(self.services, build_registry())
        trials = []
        for proposal in request.proposals.proposals:
            routed = store.get("recharness:proposal:" + proposal.proposal_id)
            if not routed or routed["proposal"] != proposal.model_dump(mode="json"):
                raise ValueError("Routed proposal provenance changed")
            scope = arm_scope(ctx, arms[routed["arm_id"]])
            details = planner.run(PlanInput(ctx, proposal, scope, request.knowledge),
                                  scope_id=f"{ctx.round_id}:{proposal.proposal_id}:plan")
            # Freeze even unlimited controls (None): an LLM cannot quietly shrink the group budget.
            limits = {k: v for k, v in ctx.scenario.execution.model_dump().items()
                      if k not in {"parameters", "entrypoint"}}
            if any(getattr(details.execution, k) is not None and getattr(details.execution, k) != v
                   for k, v in limits.items()):
                raise ValueError("Grouped trial changed the shared resource budget")
            details = details.model_copy(update={"execution": details.execution.model_copy(update=limits)})
            plan = ExperimentPlan(experiment_id=proposal.proposal_id, round_id=ctx.round_id,
                parent_id=ctx.champion.experiment_id, protocol_id=ctx.scenario.protocol_id,
                proposal=proposal, details=details, constraints=scope.constraints)
            store.put_once("recharness:authorized:" + plan.experiment_id, plan.model_dump(mode="json"))
            if self.services.run_experiment is None:
                raise ValueError("Grouped selection requires the shared execution service")
            result = self.services.run_experiment(plan, ctx)
            if (result.experiment_id, result.round_id, result.kind, result.protocol_id) != (
                    plan.experiment_id, plan.round_id, plan.kind, plan.protocol_id):
                raise ValueError("Group execution returned a different experiment")
            if result.disposition in {"budget_exhausted", "cancelled"}:
                raise BudgetExceeded(result.error or result.disposition)
            if result.disposition == "framework_error":
                raise RuntimeError(result.error or "Grouped execution framework failure")
            trials.append({"plan": plan.model_dump(mode="json"), "result": result.model_dump(mode="json"),
                           "routing": {"arm_id": routed["arm_id"], "jump": routed["jump"]}})
        good = [r for r in trials if valid(ExperimentResult.model_validate(r["result"]), ctx)]
        best = max(good, key=lambda r: utility(ExperimentResult.model_validate(r["result"]), ctx.scenario)) if good else trials[0]
        group = {"round_id": ctx.round_id, "parent": ctx.champion.model_dump(mode="json"),
                 "trials": trials, "selected": best["result"]["experiment_id"], "retuning": decision["retuning"]}
        store.put_once(f"recharness:group:{ctx.round_id}", group)
        if store.get(f"recharness:group:{ctx.round_id}") != group:
            raise ValueError("Measured group changed on replay")
        selected = best["plan"]["proposal"]["proposal_id"]
        store.put_once(f"selected_formal_plan:{ctx.round_id}:{selected}", best["plan"])
        write_json(ctx.run_dir / "rounds" / ctx.round_id / "recharness-group.json", group)
        return Selection(proposal_id=selected, rationale=f"Best of {len(good)} valid shared-parent formal trials")



def update_state(state, group, ctx, settings):
    """Pure transition; the caller publishes it with the framework's staged update."""
    import copy
    state = copy.deepcopy(state)
    if group["round_id"] in state["processed_groups"]:
        return state
    trials = [(row["routing"], ExperimentResult.model_validate(row["result"]))
              for row in group["trials"]]
    good = [utility(result, ctx.scenario) for _, result in trials if valid(result, ctx)]
    mean = sum(good) / len(good) if good else 0.
    std = math.sqrt(sum((value - mean)**2 for value in good) / len(good)) if good else 0.
    parent = utility(ctx.champion, ctx.scenario)
    feedback = []
    for meta, result in trials:
        ok = valid(result, ctx)
        advantage = (utility(result, ctx.scenario) - mean) / (std + 1e-8) if ok else None
        reward = int(ok and advantage > 0 and utility(result, ctx.scenario) >= parent)
        deferred = meta["jump"] and ok
        if not deferred:
            posterior = state["posteriors"].setdefault(meta["arm_id"], [1., 1.])
            posterior[0 if reward else 1] += 1
        feedback.append({"experiment_id": result.experiment_id, "arm_id": meta["arm_id"],
                         "valid": ok, "advantage": advantage, "reward": reward,
                         "credit": "deferred" if deferred else "immediate"})
    pending = state["pending"]
    promotion = None
    if pending:
        best = ExperimentResult.model_validate(pending["best"])
        for _, result in trials:
            if valid(result, ctx) and utility(result, ctx.scenario) > utility(best, ctx.scenario):
                best = result
        pending["best"] = best.model_dump(mode="json")
        pending["remaining"] -= 1
        if pending["remaining"] == 0:
            accepted = utility(best, ctx.scenario) - pending["base_utility"] > settings.jump_margin
            posterior = state["posteriors"].setdefault(pending["arm_id"], [1., 1.])
            posterior[0 if accepted else 1] += 1
            state["jump_decisions"].append({**pending, "accepted": accepted, "round_id": ctx.round_id})
            state["pending"] = None
            if accepted:
                promotion = best
    elif not group["retuning"]:
        local = [result for meta, result in trials if not meta["jump"] and valid(result, ctx)]
        if local:
            promotion = max(local, key=lambda result: utility(result, ctx.scenario))
        jumps = [(meta, result) for meta, result in trials if meta["jump"] and valid(result, ctx)]
        if jumps:
            meta, best = max(jumps, key=lambda item: utility(item[1], ctx.scenario))
            state["pending"] = {"arm_id": meta["arm_id"], "best": best.model_dump(mode="json"),
                "base_utility": max(state["score_history"][-1],
                    utility(promotion, ctx.scenario) if promotion else parent),
                "remaining": settings.retune_rounds, "started": ctx.round_id}
    state["score_history"].append(max(state["score_history"][-1],
        utility(promotion, ctx.scenario) if promotion else state["score_history"][-1]))
    state["promotion"] = promotion.model_dump(mode="json") if promotion else None
    state["processed_groups"].append(group["round_id"])
    state["last_feedback"] = feedback
    return state


class RecHarnessSearchPolicy:
    """Settle measured outcomes before any fallible LLM evolution step."""
    def __init__(self, services: MethodServices):
        self.services = services
        self.settings = services.method_config("recharness", RecHarnessConfig)

    def prepare_round(self, ctx, round_number: int) -> RoundDirective:
        state = self.services.store.get(STATE) or initial_state(ctx)
        if state["pending"]:
            ctx = ctx.model_copy(update={"champion": ExperimentResult.model_validate(state["pending"]["best"])})
        return RoundDirective(ctx=ctx)

    def allow_subexperiment(self, plan: ExperimentPlan, ctx) -> bool:
        if plan.kind == "probe":
            return True
        decision = self.services.store.get(f"recharness:route:{ctx.round_id}") or {}
        return (plan.kind == "formal" and plan.round_id == ctx.round_id
            and plan.parent_id == ctx.champion.experiment_id and plan.protocol_id == ctx.scenario.protocol_id
            and decision.get("parent_code") == ctx.champion.code_version
            and self.services.store.get("recharness:authorized:" + plan.experiment_id) == plan.model_dump(mode="json"))

    def on_no_proposal(self, ctx, round_number: int) -> ExperimentResult | None:
        return None

    def settle_trial(self, ctx, result: ExperimentResult, round_number: int) -> None:
        store = self.services.store
        group = store.get(f"recharness:group:{ctx.round_id}")
        if not group or group["selected"] != result.experiment_id:
            raise ValueError("Settlement requires its complete attributed group")
        selected = next(row for row in group["trials"] if row["result"]["experiment_id"] == result.experiment_id)
        if selected["result"] != result.model_dump(mode="json") or group["parent"] != ctx.champion.model_dump(mode="json"):
            raise ValueError("Settlement result or parent differs from the frozen group")
        with store.stage_updates() as stage:
            old = stage.get(STATE) or initial_state(ctx)
            if ctx.round_id not in old["processed_groups"]:
                state = update_state(old, group, ctx, self.settings)
                if state.get("promotion"):
                    stage.update_champion(state["promotion"], ctx.scenario.direction,
                        ctx.scenario.metric, ctx.scenario.protocol_id)
                state["skill"] = [*state["skill"], {"round": ctx.round_id, "feedback": state["last_feedback"],
                    "trials": [{"arm": row["routing"]["arm_id"], "hypothesis": row["plan"]["proposal"]["hypothesis"],
                                "status": row["result"]["status"], "validation_metrics": row["result"]["metrics"]}
                               for row in group["trials"]]}][-8:]
                stage.set(STATE, state)
        write_json(ctx.run_dir / "policies" / ctx.round_id / "recharness.json", store.get(STATE))

    def should_stop(self, round_number: int) -> str | None:
        return None
