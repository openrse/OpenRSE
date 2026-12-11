"""Proposal selection method implementations."""
from __future__ import annotations
import json
import math
from openrse.contracts import ExperimentPlan, PlanDetails, ScopeSpec, Selection
from openrse.methods import MethodServices
from openrse.methods import method_prompt
from openrse.proposal.interfaces import PlanInput, SelectInput
from openrse.proposal.interfaces import complete, selection_response
from openrse.proposal.methods.common import ActionMethod, active_rule_content
from openrse.proposal.methods.planning import planning_requirements


class ModelEstimateSelector:
    def __init__(self, services: MethodServices):
        self.services = services
        self.reasoner = services.reasoner

    def __call__(self, request: SelectInput) -> Selection:
        return complete(self.reasoner, "select_proposal", {
            **method_prompt("model_estimate"),
            "method_requirements": planning_requirements(self.services.config.methods.build_plan),
            "goal": request.ctx.scenario.goal,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "proposals": request.proposals.model_dump(mode="json")["proposals"],
            "capabilities": {k: v.model_dump(mode="json") for k,v in request.ctx.capabilities.items()},
            "statistics": self.services.store.get("action_statistics", {}),
            "knowledge": request.knowledge.model_dump(mode="json"),
            "research_rules": active_rule_content(self.services, request.ctx),
        }, selection_response(request.proposals.proposals), Selection)


class ProbeScreeningSelector(ActionMethod):

    def __call__(self, request: SelectInput) -> Selection:
        from openrse.runtime.budget import BudgetExceeded, child_budget, completion_groups

        ctx = request.ctx
        scored = []
        evidence = []
        measurements = {}
        ledger = getattr(getattr(self.services, "runner", None), "ledger", None)
        config = self.services.config.budget
        reserve = config.formal_reserve_calls + len(completion_groups(
            self.services.config, request, purpose="screening")) * min(
                self.services.config.agent_step_limit, config.min_agent_calls)
        try:
            with child_budget(ledger, f"screening:{ctx.round_id}", max_calls=config.probe_max_calls,
                              reserve_calls=reserve):
                self._measure(request, scored, evidence, measurements)
        except BudgetExceeded as exc:
            if exc.scope != "sub_budget":
                raise
            # A local screening limit must preserve measured candidates and the formal allowance.
            for index, proposal in enumerate(request.proposals.proposals):
                experiment_id = f"probe-{ctx.round_id}-{index}"
                if experiment_id not in measurements:
                    measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                        "status": "not_measured", "reason": str(exc), "budget_scope": exc.scope}
            self.services.store.add_event("probe_budget_stopped", {
                "round": ctx.round_id, "valid_probes": len(scored), "message": str(exc)})
        self.services.store.set(f"probe_selection:{ctx.round_id}", {"candidates": measurements, "evidence": evidence})
        if not scored:
            raise ProbeSelectionError("All measured probes failed", evidence)
        _, proposal_id, experiment, code = min(scored)
        return Selection(proposal_id=proposal_id, rationale=f"Best measured score among {len(scored)} valid probes",
                          probe_experiment_id=experiment, probe_code_version=code,
                          probe_evidence={"experiment_id": experiment, **measurements[experiment]})

    def _measure(self, request, scored, evidence, measurements):
        from openrse.runtime.budget import BudgetExceeded, child_budget

        ledger = getattr(getattr(self.services, "runner", None), "ledger", None)
        pool = self.services.config.budget.probe_max_calls
        calls = max(1, pool // max(1, len(request.proposals.proposals))) if pool is not None else None
        for index, proposal in enumerate(request.proposals.proposals):
            experiment_id = f"probe-{request.ctx.round_id}-{index}"
            scope_key = None
            try:
                with child_budget(ledger, f"probe-candidate:{experiment_id}", max_calls=calls):
                    scope_key = ledger.active_budget_key() if ledger is not None and calls is not None else None
                    self._measure_one(request, index, proposal, scored, evidence, measurements)
            except BudgetExceeded as exc:
                if exc.scope != "sub_budget" or scope_key is None or exc.budget_key != scope_key:
                    raise
                reference = f"result:{experiment_id}"
                actual = self.services.store.get(reference)
                if actual is not None:
                    if reference not in evidence:
                        evidence.append(reference)
                    measurements.setdefault(experiment_id, {"proposal_id": proposal.proposal_id,
                        "status": actual.get("disposition", actual.get("status")), "reference": reference,
                        "reason": actual.get("error") or str(exc), "budget_scope": exc.scope})
                else:
                    measurements.setdefault(experiment_id, {"proposal_id": proposal.proposal_id,
                        "status": "not_measured", "reason": str(exc), "budget_scope": exc.scope})
                self.services.store.add_event("probe_candidate_budget_stopped", {
                    "experiment_id": experiment_id, "message": str(exc), "budget_key": scope_key})

    def _measure_one(self, request, index, proposal, scored, evidence, measurements):
        ctx = request.ctx
        if ctx.scenario.source_mode != "source" and not proposal.action and not proposal.intervention_id:
            raise ValueError("Probe screening requires executable action proposals")
        experiment_id = f"probe-{ctx.round_id}-{index}"
        prior_failure = self.services.store.get(f"probe_planning_failed:{experiment_id}")
        if prior_failure:
            evidence.append(f"result:{experiment_id}")
            measurements[experiment_id] = prior_failure
            return
        if ctx.scenario.source_mode == "source":
            from openrse.methods import build_registry
            from openrse.proposal.steps import BuildPlanStep
            budget = ctx.scenario.probe_execution
            # Phase is explicit; keep the original formal scenario as the reference.
            probe_ctx = ctx
            probe_scope = ScopeSpec(task_id=ctx.scenario.task_id, constraints=[*ctx.scenario.constraints,
                "This is a screening probe. Use the supplied execution budget equally for every candidate. "
                "Leave unspecified probe limits unset; the task execution protocol supplies its bounded defaults. "
                "Do not change the formal evaluation protocol or treat a probe score as a formal result."])
            from openrse.tasks.base import InvalidProposalAction
            from pydantic import ValidationError
            try:
                details = BuildPlanStep(self.services, self.services.registry or build_registry()).run(
                    PlanInput(probe_ctx, proposal, probe_scope, request.knowledge, kind="probe"), scope_id=f"{experiment_id}:plan")
            except (InvalidProposalAction, ValidationError) as exc:
                # An invalid candidate plan must not suppress another candidate's measurement.
                # The step receipt retains the error; provider/budget/system errors propagate.
                reference = f"result:{experiment_id}"
                from openrse.contracts import ArtifactBundle, ExperimentResult
                from openrse.execution.methods import safe_diagnostic
                from openrse.workflow import write_json
                reason = (str(exc) if isinstance(exc, InvalidProposalAction) else
                          json.dumps(exc.errors(include_input=False, include_context=False, include_url=False)))
                reason = safe_diagnostic(self.services, {"reason": reason})["reason"][:3000]
                directory = ctx.run_dir / "rounds" / ctx.round_id / "experiments" / experiment_id
                failed_plan = ExperimentPlan(kind="probe", round_id=ctx.round_id,
                    experiment_id=experiment_id, parent_id=ctx.champion.experiment_id,
                    protocol_id=ctx.scenario.protocol_id, proposal=proposal, constraints=ctx.scenario.constraints,
                    details=PlanDetails(implementation_task="Planning failed before executable instructions were accepted.",
                        changes=proposal.action, execution=budget,
                        checks=["Planning failure; this record was not submitted for execution."]))
                failed = ExperimentResult(experiment_id=experiment_id, round_id=ctx.round_id, kind="probe",
                    status="failed", disposition="infeasible", stage="build_plan", protocol_id=ctx.scenario.protocol_id,
                    error="Probe planning failed: " + reason,
                    artifacts=ArtifactBundle(workspace=directory / "workspace"))
                self.services.store.put_once(f"execution_plan:{experiment_id}", failed_plan.model_dump(mode="json"))
                self.services.store.put_once(reference, failed.model_dump(mode="json"))
                write_json(directory / "plan.json", failed_plan)
                write_json(directory / "result.json", failed)
                evidence.append(reference)
                measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                    "status": "planning_failed", "error_type": type(exc).__name__, "reason": reason, "reference": reference,
                    "step_reference": f"step:{experiment_id}:plan:build_plan"}
                self.services.store.put_once(f"probe_planning_failed:{experiment_id}", measurements[experiment_id])
                return
            # Equal budgets are a selector invariant, not a candidate's preference.
            execution = details.execution.model_dump(exclude_unset=True, exclude_none=True)
            limits = budget.model_dump(exclude_unset=True, exclude_none=True)
            for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users",
                          "timeout_seconds", "initialization"):
                execution.pop(field, None)
                if field in limits:
                    execution[field] = limits[field]
            details = details.model_copy(update={"execution": type(details.execution).model_validate(execution)})
        else:
            details = PlanDetails(implementation_task=f"Apply {proposal.action}" if proposal.action else proposal.hypothesis,
                                  changes=proposal.action, checks=[proposal.verification])
        plan = ExperimentPlan(kind="probe", round_id=ctx.round_id,
            experiment_id=experiment_id, parent_id=ctx.champion.experiment_id,
            protocol_id=ctx.scenario.protocol_id, proposal=proposal,
            constraints=probe_scope.constraints if ctx.scenario.source_mode == "source" else ctx.scenario.constraints,
            details=details)
        result = self.services.run_experiment(plan, ctx)
        reference = f"result:{experiment_id}"
        evidence.append(reference)
        if result.disposition in {"budget_exhausted", "cancelled"}:
            from openrse.runtime.budget import BudgetExceeded
            last = result.attempts[-1].evidence if result.attempts else {}
            measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                "status": result.disposition, "reference": reference, "reason": result.error}
            raise BudgetExceeded(result.error or result.disposition,
                                 scope="cancelled" if result.disposition == "cancelled" else last.get("budget_scope", "task"),
                                 budget_key=last.get("budget_key"))
        if result.disposition == "framework_error":
            from openrse.execution.interfaces import FrameworkFailure
            raise FrameworkFailure({"message": result.error or "Probe shared execution failed", "result": reference})
        if result.protocol_id != ctx.scenario.protocol_id:
            raise ValueError("Probe result protocol differs from the planned protocol")
        measurements[experiment_id] = {"proposal_id": proposal.proposal_id, "status": result.status,
            "metrics": result.metrics, "checks_passed": result.checks_passed, "reference": reference}
        score = result.metrics.get(ctx.scenario.metric)
        if result.status == "success" and result.checks_passed and score is not None and math.isfinite(score):
            from openrse.runtime.research_context import execution_evidence
            execution_checks = result.attempts[-1].evidence if result.attempts else {}
            measurements[experiment_id].update(
                execution=execution_evidence(self.services, ctx, plan)["candidate_execution"],
                code_version=result.code_version,
                artifacts=result.artifacts.model_dump(mode="json"),
                observations=[feedback.model_dump(mode="json") for feedback in result.analysis.feedback]
                             if result.analysis else [],
                intent_checks=execution_checks.get("implementation", {}).get("intent_checks", []),
                mechanism_checks=execution_checks.get("training", {}).get("mechanism_checks", []),
                observation_issues=execution_checks.get("observation_issues", {}))
            scored.append((score if ctx.scenario.direction == "min" else -score, proposal.proposal_id,
                           plan.experiment_id, result.code_version))


class ProbeSelectionError(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence
