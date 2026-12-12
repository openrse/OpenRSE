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

# Compatibility aliases name the same explicit composition or individual method.
ResultAndProcessEvidence = DefaultEvidenceComposition
ReflectiveMemoryDistiller = ReflectiveSummaryDistiller


def register_methods(registry: MethodRegistry) -> None:
    from openrse.evolution.methods.evorec import (
        DISTILL_CONFIG, UPDATE_CONFIG, EvoRecDistillConfig, EvoRecLibraryConfig,
        EvoRecPeriodicSkills, EvoRecSearchConfig, EvoRecSearchPolicy, EvoRecSkillLibrary,
        validate_skill_distillation,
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
    registry.register_alias(
        "apply_update", "default", "context_memory", version="2",
        description="Use the context_memory instance.",
    )
    registry.register(
        "distill_experience", "evorec_periodic_skills", EvoRecPeriodicSkills,
        capability="reason", budget_group="feedback",
        config_type=EvoRecDistillConfig, config_key=DISTILL_CONFIG, validator=validate_skill_distillation,
        description="Distill evidence-linked skill patches from a verdict-balanced trajectory window.",
    )
    registry.register(
        "apply_update", "evorec_skill_library", EvoRecSkillLibrary, capability="program",
        config_type=EvoRecLibraryConfig, config_key=UPDATE_CONFIG,
        description="Update the versioned skill library and apply ordinary context-memory updates.",
    )
    registry.register_policy(
        "evorec_plateau", EvoRecSearchPolicy, config_type=EvoRecSearchConfig,
        description="Promote greedily and stop after a configured number of rounds without improvement.",
    )
