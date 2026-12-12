"""Bind the formal model planner to fixed DualEvolve execution budgets."""

from openrse.contracts import ExecutionSpec, PlanDetails
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.methods.planning import ModelPlanBuilder
from openrse.runtime.research_context import experiment_context


class DualEvolvePlanBuilder(ModelPlanBuilder):
    def __call__(self, request: PlanInput) -> PlanDetails:
        details = super().__call__(request)
        effective = experiment_context(self.services, request.ctx, request.kind)["effective_execution"]
        execution = details.execution.model_dump()
        # Keep the selected intervention and entry point while matching the
        # measured incumbent's controls for all formal promotion decisions.
        for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users",
                      "timeout_seconds", "initialization"):
            execution[field] = effective.get(field)
        return details.model_copy(update={"execution": ExecutionSpec.model_validate(execution)})
