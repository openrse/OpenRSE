"""Required workflow steps and invariants, independent of chosen methods."""

from openrse.contracts import KnowledgeBundle, PlanDetails, ProposalBatch, ScopeSpec, Selection
from openrse.methods import WorkflowStep
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, PlanInput, ScopeInput, SelectInput


class ResolveScopeStep(WorkflowStep[ScopeInput, ScopeSpec]):
    name = "resolve_scope"
    input_type = ScopeInput
    output_type = ScopeSpec

    def validate_result(self, request: ScopeInput, result: ScopeSpec) -> None:
        if result.task_id != request.ctx.scenario.task_id:
            raise ValueError("Resolved scope must refer to the current task.")
        if any(constraint not in result.constraints for constraint in request.ctx.scenario.constraints):
            raise ValueError("Resolved scope must preserve every task constraint.")


class RetrieveKnowledgeStep(WorkflowStep[KnowledgeInput, KnowledgeBundle]):
    name = "retrieve_knowledge"
    input_type = KnowledgeInput
    output_type = KnowledgeBundle


class GenerateProposalsStep(WorkflowStep[GenerateInput, ProposalBatch]):
    name = "generate_proposals"
    input_type = GenerateInput
    output_type = ProposalBatch

    def validate_result(self, request: GenerateInput, result: ProposalBatch) -> None:
        if len(result.proposals) != request.count:
            raise ValueError("Generated candidate count differs from configured proposal_count.")
        ids = [proposal.proposal_id for proposal in result.proposals]
        if any(not proposal_id.strip() for proposal_id in ids):
            raise ValueError("Proposal IDs must be nonempty.")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate proposal IDs")


class SelectProposalStep(WorkflowStep[SelectInput, Selection]):
    name = "select_proposal"
    input_type = SelectInput
    output_type = Selection

    def validate_result(self, request: SelectInput, result: Selection) -> None:
        ids = [proposal.proposal_id for proposal in request.proposals.proposals]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate proposal IDs make selection ambiguous.")
        if result.proposal_id not in ids:
            raise ValueError("Selection does not refer to a generated proposal.")


def validate_source_plan(services, request: PlanInput, details: PlanDetails) -> None:
    """Apply the source-mode execution and observation contract to a plan."""
    scenario = request.ctx.scenario
    if scenario.source_mode != "source":
        return
    adapter = getattr(services, "adapter", None)
    resolver = getattr(adapter, "resolve_execution_spec", None)
    if callable(resolver):
        resolver(scenario, request.kind, details.execution)
    else:
        defaults = scenario.execution.model_dump(exclude_none=True)
        supplied = details.execution.model_dump(exclude_unset=True, exclude_none=True)
        merged = {**defaults, **supplied,
                  "parameters": {**defaults.get("parameters", {}), **supplied.get("parameters", {})}}
        for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users", "timeout_seconds"):
            maximum = defaults.get(field)
            if maximum is not None and merged.get(field, maximum) > maximum:
                raise ValueError(f"Plan {field} exceeds the declared task execution budget")
        for field in ("training_user_limit", "initialization"):
            if field in defaults and merged.get(field) != defaults[field]:
                raise ValueError(f"Plan {field} differs from the fixed task execution control")
    from openrse.proposal.interfaces import selected_source_action_matches
    if not selected_source_action_matches(request.proposal, details, scenario.execution.parameters):
        raise ValueError("Source execution parameters differ from the selected proposal action")
    selected = request.selection.probe_evidence if request.selection else {}
    if selected:
        from openrse.runtime.research_context import research_execution
        expected = dict(selected["execution"])
        if selected.get("proposal_id") != request.proposal.proposal_id:
            raise ValueError("Selected probe evidence refers to a different proposal")
        if scenario.execution.initialization is not None:
            expected["initialization"] = scenario.execution.initialization
        if research_execution(details.execution) != expected:
            raise ValueError("Formal planner output differs from the selected probe research execution")
    from openrse.execution.interfaces import observation_capabilities, validate_observations
    validate_observations(details, observation_capabilities(adapter, scenario))
    names = [observation.name for observation in details.observations]
    if len(names) != len(set(names)):
        raise ValueError("Frozen observation names must be unique within a plan")
    from openrse.proposal.methods import observation_requirements
    required = set(observation_requirements(services)["required_kinds"])
    actual = {observation.kind for observation in details.observations if observation.required}
    if required - actual:
        raise ValueError("Source plan lacks required frozen observations: " + ", ".join(sorted(required - actual)))


class BuildPlanStep(WorkflowStep[PlanInput, PlanDetails]):
    name = "build_plan"
    input_type = PlanInput
    output_type = PlanDetails

    def validate_result(self, request: PlanInput, result: PlanDetails) -> None:
        if not result.implementation_task.strip():
            raise ValueError("An experiment plan must describe its implementation task.")
        if result.parent_ranking_control is not None and not getattr(
            getattr(self.services, "adapter", None), "supports_parent_ranking_control", False
        ):
            raise ValueError("The selected task protocol cannot run a parent ranking control.")
        validate_source_plan(self.services, request, result)

