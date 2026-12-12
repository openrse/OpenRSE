"""Execution method registration and exports; implementations live in sibling modules."""
from openrse.methods import MethodRegistry
from openrse.execution.methods.common import (
    task_context,
    agent_limits,
    check_job,
    safe_diagnostic,
    command_failure,
)
from openrse.execution.methods.repository import (
    AnalyzeRepositoryMethod,
    _evidence_file,
    checked_alignment,
    requested_feasibility,
    feasibility,
    checked_references,
    alignment_record,
)
from openrse.execution.methods.implementation import (
    ImplementAndCheckMethod,
    IntentVerificationMethod,
)
from openrse.execution.methods.training import (
    RunTrainingMethod,
    MechanismVerificationMethod,
)
from openrse.execution.methods.evaluation import (
    FixedProtocolEvaluationMethod,
)
from openrse.execution.methods.analysis import (
    EffectAnalysisMethod,
    HypothesisAnalysisMethod,
    combine_analysis,
)
from openrse.execution.methods.segments import (
    SegmentDiagnosticsMethod,
)


from openrse.execution.methods.recrsi import RecrsiImplementationMethod, validate_recrsi_implementation


def register_methods(registry: MethodRegistry) -> MethodRegistry:
    registry.register(
        "implement_and_check", "recrsi_implementation", RecrsiImplementationMethod,
        capability="reason", validator=validate_recrsi_implementation,
        description="Verify executable intent and enforce the source targets declared by the frozen program.",
    )
    for name, factory, method_capability, description in (
        ("analyze_repository", AnalyzeRepositoryMethod, "code", "Analyze repository with a bounded coding subagent."),
        ("implement_and_check", ImplementAndCheckMethod, "code", "Implement the plan and repair failed checks."),
        ("run_training", RunTrainingMethod, "reason", "Run adapter training and retain its command log."),
    ):
        registry.register(name, "default", factory,
                          version="4" if name in {"analyze_repository", "implement_and_check"} else "1",
                          capability=method_capability,
                          description=description)
    registry.register("evaluate", "fixed_protocol", FixedProtocolEvaluationMethod,
                      capability="program",
                      description="Run validation under the fixed scenario protocol through the task adapter.")
    registry.register_alias("evaluate", "default", "fixed_protocol", version="2",
                            description="Use the independent fixed-protocol evaluation method.")
    registry.register("analyze_result", "effect_analysis", EffectAnalysisMethod,
                      capability="program",
                      description="Calculate observed metric effect against the parent, without model interpretation.")
    registry.register("analyze_result", "hypothesis_analysis", HypothesisAnalysisMethod,
                      capability="reason", budget_group="feedback",
                      description="Interpret the measured evidence against the proposal hypothesis.")
    registry.set_combiner("analyze_result", combine_analysis)
    registry.register_composite("analyze_result", "default", ["effect_analysis", "hypothesis_analysis"],
                                version="2", description="Explicitly combine effect and hypothesis analysis instances.")
    for name, method_id, factory, method_capability, description in (
        ("implement_and_check", "intent_verification", IntentVerificationMethod, "reason",
         "Verify that source changes implement the proposed research intent."),
        ("run_training", "mechanism_verification", MechanismVerificationMethod, "reason",
         "Verify activation of the proposed mechanism during training and prediction."),
        ("analyze_result", "segment_diagnostics", SegmentDiagnosticsMethod, "program",
         "Diagnose task-specific user/item segments with segment evaluation evidence."),
    ):
        registry.register(name, method_id, factory, version="4" if method_id == "segment_diagnostics" else "3",
                          capability=method_capability,
                          description=description)
    return registry
