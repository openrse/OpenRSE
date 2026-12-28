"""The proposal workflow order; step methods are resolved independently."""

from dataclasses import replace
import hashlib
import json

from openrse.contracts import ExperimentPlan, PlanDetails, ResearchContext
from openrse.methods import MethodRegistry, MethodServices
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, PlanInput, ScopeInput, SelectInput
from openrse.proposal.steps import (
    BuildPlanStep, GenerateProposalsStep, ResolveScopeStep, RetrieveKnowledgeStep, SelectProposalStep,
    validate_source_plan,
)
from openrse.tasks.base import InvalidProposalAction
from openrse.workflow import step, write_json


class ProposalModule:
    def __init__(self, services: MethodServices, registry: MethodRegistry):
        self.services = services
        self.resolve_scope = ResolveScopeStep(services, registry)
        self.retrieve_knowledge = RetrieveKnowledgeStep(services, registry)
        self.generate_proposals = GenerateProposalsStep(services, registry)
        self.select_proposal = SelectProposalStep(services, registry)
        self.build_plan = BuildPlanStep(services, registry)

    def _repair_plan(self, request: PlanInput, draft: PlanDetails) -> PlanDetails:
        # Keep the original successful planning receipt immutable. Reuse a repair
        # only if its selected proposal, source evidence, constraints and draft match.
        packet = [item.model_dump(mode="json") for item in (
            request.ctx, request.proposal, request.scope, request.knowledge, draft
        )]
        packet.append(request.selection.model_dump(mode="json") if request.selection else None)
        encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        identity = dict(self.build_plan.identity, repair_version="1", inputs_sha256=hashlib.sha256(encoded).hexdigest())
        correction = (
            "Correct the previous plan. The selected proposal.action is authoritative. "
            "Return it verbatim as changes, including all keys, values and nesting. "
            "Rewrite implementation_task and checks to explain only that selected action. "
            "Discard conflicting details from the draft. Put additional explanation in "
            "implementation_task or checks, never in changes. Previous draft: "
            + draft.model_dump_json()
        )
        scope = request.scope.model_copy(update={"constraints": [*request.scope.constraints, correction]})
        corrected_request = replace(request, scope=scope)

        def validate(result):
            self.build_plan.validate_result(request, result)
            if result.changes != request.proposal.action:
                raise ValueError("Formal plan differs from selected action after correction")
            return result

        def repair():
            # Use the already bound planner so its configured harness and budget apply.
            return validate(self.build_plan.method(corrected_request))

        raw = step(self.services.store, request.ctx.round_id, self.build_plan.name, repair,
                   method=identity, scope_id=f"{request.ctx.round_id}:plan_action_repair")
        return validate(PlanDetails.model_validate(raw))

    def run(self, ctx: ResearchContext, *, count: int | None = None,
            constraints: tuple[str, ...] | list[str] = ()) -> ExperimentPlan:
        if ctx.plan_revision or ctx.revision_of or ctx.revision_reason:
            raise ValueError("A new proposal requires a new research round.")
        scope = self.resolve_scope.run(ScopeInput(ctx))
        if constraints:
            scope = scope.model_copy(update={"constraints": [*scope.constraints, *constraints]})
        knowledge = self.retrieve_knowledge.run(KnowledgeInput(ctx, scope))
        proposals = self.generate_proposals.run(GenerateInput(
            ctx, scope, knowledge, self.services.config.proposal_count if count is None else count,
        ))
        selection = self.select_proposal.run(SelectInput(ctx, proposals, knowledge))
        proposal = next(candidate for candidate in proposals.proposals if candidate.proposal_id == selection.proposal_id)
        measured_plan = self.services.store.get(f"selected_formal_plan:{ctx.round_id}:{selection.proposal_id}")
        if measured_plan is not None:
            plan = ExperimentPlan.model_validate(measured_plan)
            if (plan.proposal != proposal or plan.round_id != ctx.round_id or plan.kind != "formal"
                    or plan.parent_id != (ctx.champion.experiment_id if ctx.champion else None)
                    or plan.protocol_id != ctx.scenario.protocol_id):
                raise ValueError("Selected formal experiment does not match its proposal, parent or protocol")
            request = PlanInput(ctx, proposal, scope, knowledge, selection)
            validate_source_plan(self.services, request, plan.details)
            implementation = self.services.config.probe_selection == "implementation"
            expected_probe_id = selection.probe_experiment_id if implementation else None
            expected_probe_version = selection.probe_code_version if implementation else None
            if (plan.probe_experiment_id != expected_probe_id
                    or plan.probe_code_version != expected_probe_version):
                raise ValueError("Selected formal experiment probe binding differs from its selection")
            if expected_probe_id:
                raw_probe = self.services.store.get("execution_plan:" + expected_probe_id)
                if raw_probe is None:
                    raise ValueError("Selected implementation lacks its frozen probe plan")
                probe = ExperimentPlan.model_validate(raw_probe)
                if probe.proposal != proposal or probe.kind != "probe":
                    raise ValueError("Selected implementation belongs to a different proposal")
                if plan.details.observations != probe.details.observations:
                    raise ValueError("Formal plan differs from the selected probe's frozen observations")
            directory = ctx.run_dir / "rounds" / ctx.round_id
            write_json(directory / "proposal.json", {"candidates": proposals.model_dump(mode="json"),
                                                      "selection": selection.model_dump(mode="json")})
            write_json(directory / "plan.json", plan)
            return plan
        request = PlanInput(ctx, proposal, scope, knowledge, selection)
        details = self.build_plan.run(request)
        if proposal.action and ctx.scenario.source_mode != "source":
            normalize = getattr(self.services.adapter, "normalize_action", None)
            if ctx.scenario.source_mode != "source" and normalize and details.changes:
                try:
                    normalized = normalize(details.changes)
                except InvalidProposalAction:
                    normalized = None
                if normalized == proposal.action:
                    details = details.model_copy(update={"changes": normalized})
            if details.changes and details.changes != proposal.action:
                if self.services.config.model.backend != "litellm":
                    raise ValueError("Formal plan differs from selected action")
                details = self._repair_plan(request, details)
            details = details.model_copy(update={"changes": proposal.action})
        plan = ExperimentPlan(experiment_id=f"exp-{ctx.round_id}", round_id=ctx.round_id,
                              proposal=proposal, parent_id=ctx.champion.experiment_id if ctx.champion else None,
                              protocol_id=ctx.scenario.protocol_id, details=details,
                              constraints=list(scope.constraints),
                              probe_experiment_id=selection.probe_experiment_id if self.services.config.probe_selection == "implementation" else None,
                              probe_code_version=selection.probe_code_version if self.services.config.probe_selection == "implementation" else None)
        directory = ctx.run_dir / "rounds" / ctx.round_id
        write_json(directory / "proposal.json", {"candidates": proposals.model_dump(mode="json"),
                                                   "selection": selection.model_dump(mode="json")})
        write_json(directory / "plan.json", plan)
        return plan

