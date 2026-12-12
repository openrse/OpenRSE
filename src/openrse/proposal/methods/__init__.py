"""Proposal method registration and exports; implementations live in sibling modules."""
from openrse.methods import MethodRegistry
from openrse.proposal.methods.scope import (
    OpenScopeResolver,
    ConstrainedScopeResolver,
)
from openrse.proposal.methods.common import (
    active_rule_content,
    ActionMethod,
)
from openrse.proposal.methods.generation import (
    EvidenceReasoningGenerator,
    unique_candidates,
    source_candidates,
    ExplicitSearchGenerator,
    action_batch,
    LearnedGenerationGenerator,
)
from openrse.proposal.methods.selection import (
    ModelEstimateSelector,
    ProbeScreeningSelector,
    ProbeSelectionError,
)
from openrse.proposal.methods.planning import (
    FeaturePlanBuilder,
    ModelPlanBuilder,
    scoped_plan,
    requested_plan,
    planning_execution_context,
    execution_budget,
    observation_requirements,
    finish_plan,
    bind_selected_execution,
    TrainingPlanBuilder,
    DecodingPlanBuilder,
    planning_requirements,
)
from openrse.proposal.methods.knowledge import PaperRetrieval, TaskDiagnostics, HistoricalExperience, combine_knowledge


def register_methods(registry: MethodRegistry) -> None:
    from .recharness import RecHarnessConfig, RecHarnessSearchPolicy, RoutedGenerator, GroupSelector, validate_group_contract
    from .virtualmle import HierarchicalMemory, VirtualMLEConfig
    registry.register_policy("recharness", RecHarnessSearchPolicy, config_type=RecHarnessConfig,
        config_key="recharness", validator=validate_group_contract,
        description="Grouped formal trials and deterministic delayed structural promotion.")
    registry.register("generate_proposals", "recharness_routed", RoutedGenerator, capability="reason",
        version="2", config_type=RecHarnessConfig, config_key="recharness",
        description="Thompson routing before arm-conditioned hypothesis generation.")
    registry.register("select_proposal", "recharness_group", GroupSelector, capability="reason",
        config_type=RecHarnessConfig, config_key="recharness", validator=validate_group_contract,
        description="Shared-parent equal-budget formal trials; reuse the measured winner.")
    registry.register("retrieve_knowledge", "virtualmle_memory", HierarchicalMemory, capability="reason",
        config_type=VirtualMLEConfig, config_key="virtualmle",
        description="Task diagnostics plus short trajectory and condition-matched portable cognition.")
    registry.register("resolve_scope", "open", OpenScopeResolver, version="1",
                      description="Open exploration while retaining every supplied task constraint.")
    registry.register("resolve_scope", "constrained", ConstrainedScopeResolver, version="1",
                      description="Exploration with a required, explicit set of task constraints.")
    registry.register_alias("resolve_scope", "default", "open", version="2")

    registry.register("retrieve_knowledge", "paper_retrieval", PaperRetrieval, version="1",
                      capability="program",
                      description="Read supplied local .md/.txt excerpts with hashes; PDF/search retrieval is pending.")
    registry.register("retrieve_knowledge", "task_diagnostics", TaskDiagnostics, version="4",
                      capability="reason",
                      description="Measured parent facts plus source-grounded Agent diagnosis; hypotheses stay separate from measurements.")
    registry.register("build_plan", "decoding_plan", DecodingPlanBuilder, version="1",
                      capability="reason",
                      description="Fixed-checkpoint decoding plan grounded in task source and measured diagnostics.")
    registry.register("retrieve_knowledge", "historical_experience", HistoricalExperience, version="1",
                      capability="program",
                      description="Retrieve task-matching, non-retracted historical memories with provenance.")
    registry.set_combiner("retrieve_knowledge", combine_knowledge)
    registry.register_composite("retrieve_knowledge", "default", [
        "paper_retrieval", "task_diagnostics", "historical_experience",
    ], version="2", description="Explicit composition of three independent knowledge providers.")

    registry.register("generate_proposals", "evidence_reasoning", EvidenceReasoningGenerator, version="1",
                      capability="reason",
                      description="Generate candidates through evidence-grounded structured reasoning.")
    registry.register("generate_proposals", "explicit_search", ExplicitSearchGenerator, version="2",
                      capability="reason",
                      description="Seeded search over a frozen source-derived candidate space; legacy action presets remain supported.")
    registry.register("generate_proposals", "learned_generation", LearnedGenerationGenerator, version="2",
                      capability="reason",
                      description="A learned proposal model guides seed mutation into new source candidates; legacy action scoring remains supported.")
    registry.register_alias("generate_proposals", "default", "evidence_reasoning", version="2")

    registry.register("select_proposal", "model_estimate", ModelEstimateSelector, version="2",
                      capability="reason",
                      description="Estimate candidate suitability from supplied evidence without running probes.")
    registry.register("select_proposal", "probe_screening", ProbeScreeningSelector, version="2",
                      capability="program",
                      description="Compare isolated equal-budget probes before formal evaluation.")
    registry.register_alias("select_proposal", "default", "model_estimate", version="2")

    registry.register("build_plan", "feature_plan", FeaturePlanBuilder, version="2",
                      capability="reason",
                      description="Plan train/inference-compatible feature changes.")
    registry.register("build_plan", "model_plan", ModelPlanBuilder, version="2",
                      capability="reason",
                      description="Plan model shape, training and checkpoint checks.")
    registry.register("build_plan", "training_plan", TrainingPlanBuilder, version="1",
                      capability="reason",
                      description="Plan training objectives, sampling, parameters, execution limits and required observations.")
    registry.register_alias("build_plan", "default", "training_plan", version="2")
