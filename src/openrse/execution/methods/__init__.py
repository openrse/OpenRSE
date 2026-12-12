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


def register_methods(registry: MethodRegistry) -> MethodRegistry:
    from .sers import InnerScreen, ScreenAnalysis, ScreenOptions, validate_screen
    from .self_evolverec import UserSimulation, CheckpointDiagnosis
    from .self_evolverec_design import DiagnosticEvaluation, validate_design
    from openrse.evolution.methods.self_evolverec import PairOptions, validate_input
    registry.register("evaluate", "sers_inner_screen", InnerScreen, capability="program",
                      config_type=ScreenOptions, validator=validate_screen,
                      description="Screen on held-out training events. Use the fixed protocol for formal trials.")
    registry.register("analyze_result", "sers_screen_analysis", ScreenAnalysis,
                      capability="reason", budget_group="feedback",
                      description="Separate probe evidence from formal effect and hypothesis analysis.")
    registry.register("evaluate", "self_evolverec_diagnostic_evaluation", DiagnosticEvaluation, version="3",
                      capability="reason", config_key="self_evolverec", config_type=PairOptions,
                      validator=validate_design,
                      description="Freeze updated diagnostics before invoking the fixed protocol evaluator.")
    registry.register("analyze_result", "self_evolverec_sim", UserSimulation, version="2",
                      capability="reason", budget_group="feedback", validator=validate_input,
                      description="Collect individual reactions to training-history recommendations.")
    registry.register("analyze_result", "self_evolverec_diag", CheckpointDiagnosis, version="2",
                      capability="reason", budget_group="feedback", validator=validate_input,
                      description="Apply paired diagnostic measurements and interpret them with SIM.")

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
