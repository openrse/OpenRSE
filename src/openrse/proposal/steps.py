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


class BuildPlanStep(WorkflowStep[PlanInput, PlanDetails]):
    name = "build_plan"
    input_type = PlanInput
    output_type = PlanDetails

    def validate_result(self, request: PlanInput, result: PlanDetails) -> None:
        if not result.implementation_task.strip():
            raise ValueError("An experiment plan must describe its implementation task.")
        if result.parent_ranking_control is not None and not getattr(
            self.services.adapter, "supports_parent_ranking_control", False
        ):
            raise ValueError("The selected task protocol cannot run a parent ranking control.")
        if request.ctx.scenario.source_mode == "source":
            resolver = getattr(self.services.adapter, "resolve_execution_spec", None)
            if callable(resolver):
                resolver(request.ctx.scenario, request.kind, result.execution)
            from openrse.proposal.interfaces import selected_source_action_matches
            if not selected_source_action_matches(request.proposal, result, request.ctx.scenario.execution.parameters):
                raise ValueError("Source execution parameters differ from the selected proposal action")
            selected = request.selection.probe_evidence if request.selection else {}
            if selected:
                from openrse.runtime.research_context import research_execution
                expected = dict(selected["execution"])
                if selected.get("proposal_id") != request.proposal.proposal_id:
                    raise ValueError("Selected probe evidence refers to a different proposal")
                if request.ctx.scenario.execution.initialization is not None:
                    expected["initialization"] = request.ctx.scenario.execution.initialization
                if research_execution(result.execution) != expected:
                    raise ValueError("Formal planner output differs from the selected probe research execution")
            from openrse.execution.interfaces import observation_capabilities, validate_observations
            validate_observations(result, observation_capabilities(self.services.adapter, request.ctx.scenario))
            names = [observation.name for observation in result.observations]
            if len(names) != len(set(names)):
                raise ValueError("Frozen observation names must be unique within a plan")
            from openrse.proposal.methods import observation_requirements
            required = set(observation_requirements(self.services)["required_kinds"])
            actual = {observation.kind for observation in result.observations if observation.required}
            if required - actual:
                raise ValueError("Source plan lacks required frozen observations: " + ", ".join(sorted(required - actual)))

