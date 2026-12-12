"""Evolution method registration and exports; implementations live in sibling modules."""
from openrse.methods import MethodRegistry
from openrse.evolution.methods.evidence import (
    result_reference,
    research_check_summary,
    ResultFeedbackEvidence,
    ProcessFeedbackEvidence,
    DefaultEvidenceComposition,
    combine_evidence,
)
from openrse.evolution.methods.distillation import (
    FactsOnlyDistiller,
    MechanismFeedbackDistiller,
    ReflectiveSummaryDistiller,
    ReusableMethodsDistiller,
    combine_experience,
)
from openrse.evolution.methods.updates import (
    ContextMemoryUpdater,
    SelectionStatisticsUpdater,
    ResearchToolsUpdater,
    ResearchModelUpdater,
    observation,
    publish,
    combine_updates,
)

from openrse.evolution.methods.dualevolve import DualEvolveOrchestration, validate_dualevolve_orchestration
from openrse.evolution.methods.dualevolve_policy import (
    DualEvolveConfig, DualEvolveSearchPolicy, POLICY_ID, validate_dualevolve_policy,
)

# Compatibility aliases name the same explicit composition or individual method.
ResultAndProcessEvidence = DefaultEvidenceComposition
ReflectiveMemoryDistiller = ReflectiveSummaryDistiller


def register_methods(registry: MethodRegistry) -> None:
    registry.register_policy(
        POLICY_ID, DualEvolveSearchPolicy, config_type=DualEvolveConfig,
        validator=validate_dualevolve_policy,
        description="Settle DualEvolve's measured lineages and fixed promotion gate before reflection.",
    )
    registry.set_combiner("select_evidence", combine_evidence)
    registry.set_combiner("distill_experience", combine_experience)
    registry.set_combiner("apply_update", combine_updates)
    registry.register(
        "select_evidence", "result_feedback", ResultFeedbackEvidence,
        description="Measured outcome feedback with result-file provenance.",
    )
    registry.register(
        "select_evidence", "process_feedback", ProcessFeedbackEvidence,
        version="2",
        description="Bounded successful, failed and skipped step/attempt feedback with event provenance.",
    )
    registry.register_composite(
        "select_evidence", "default", ["result_feedback", "process_feedback"], version="2",
        description="Compose the two independent result and process evidence instances.",
    )
    registry.register(
        "distill_experience", "facts_only", FactsOnlyDistiller,
        capability="program",
        description="Retain measured facts as ResearchInsight without reflective memory fields.",
    )
    registry.register(
        "distill_experience", "reflective_summary", ReflectiveSummaryDistiller,
        version="2", capability="reason", budget_group="feedback",
        description="Reason over evidence to produce reflective contextual memory.",
    )
    registry.register(
        "distill_experience", "reusable_methods", ReusableMethodsDistiller,
        version="2", capability="reason", budget_group="feedback",
        description="Typed extension for reusable methods with evidence and applicability validation.",
    )
    registry.register(
        "distill_experience", "mechanism_feedback", MechanismFeedbackDistiller,
        capability="reason", budget_group="feedback",
        description="Link the tested mechanism and reference design to evidence and a follow-up question.",
    )
    registry.register_alias(
        "distill_experience", "default", "reflective_summary", version="2",
        description="Use the reflective_summary instance.",
    )
    registry.register(
        "apply_update", "context_memory", ContextMemoryUpdater,
        description="Persist facts, reflective memories and reusable methods idempotently; reject unknown insight kinds.",
    )
    registry.register(
        "apply_update", "selection_statistics", SelectionStatisticsUpdater, version="2",
        description="Typed extension for attributed outcomes and versioned selection state.",
    )
    registry.register(
        "apply_update", "research_tools", ResearchToolsUpdater, version="2",
        description="Versioned applicable research rules consumed by generation and planning; not arbitrary tool-code generation.",
    )
    registry.register(
        "apply_update", "research_model", ResearchModelUpdater, version="2",
        description="Proposal-feature ridge training with online exploratory bootstrap and optional independent-run validation.",
    )
    registry.register(
        "apply_update", "dualevolve_orchestration", DualEvolveOrchestration,
        capability="reason", budget_group="feedback", validator=validate_dualevolve_orchestration,
        description="Grade the settled research group and update guidance using delayed Thompson sampling.",
    )
    registry.register_alias(
        "apply_update", "default", "context_memory", version="2",
        description="Use the context_memory instance.",
    )
