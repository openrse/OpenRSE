"""Execution inputs, feasibility decisions, observation outputs and failure contracts."""

from dataclasses import dataclass
from pathlib import Path
from pydantic import Field, field_validator, model_validator, BaseModel, ConfigDict, StrictBool
from pydantic_core import PydanticCustomError
from typing import Any, Literal
import re
from openrse.contracts import AgentTaskResult, ExperimentPlan, Contract
from openrse.execution.check_runner import observer_executions
from openrse.methods import StepInput
from openrse.tasks.base import InvalidProposalAction


@dataclass(frozen=True)
class RepositoryInput(StepInput):
    plan: ExperimentPlan
    workspace: Path
    output_dir: Path
    attempt_number: int = 1
    previous_failure: dict | None = None

    @property
    def task_id(self):
        suffix = f"-{self.attempt_number}" if self.attempt_number > 1 else ""
        return f"{self.plan.experiment_id}-analyze{suffix}"


@dataclass(frozen=True)
class ImplementationInput(StepInput):
    plan: ExperimentPlan
    workspace: Path
    directory: Path
    repository: AgentTaskResult
    retry_feedback: dict | None = None
    attempt_number: int = 1


@dataclass(frozen=True)
class TrainingInput(StepInput):
    plan: ExperimentPlan
    workspace: Path
    artifacts: Path
    directory: Path


@dataclass(frozen=True)
class EvaluationInput(StepInput):
    plan: ExperimentPlan
    workspace: Path
    artifacts: Path
    directory: Path


@dataclass(frozen=True)
class AnalysisInput(StepInput):
    plan: ExperimentPlan
    metrics: dict[str, float]
    artifacts: Path | None = None
    evidence: dict | None = None


class BlockingEvidence(Contract):
    blocker_index: int = Field(ge=0, strict=True)
    constraint_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1,
        description="Existing source or local check files, relative to workspace or output_dir.")
    requested_value: Any = Field(default=None,
        description="For execution constraints, copy this experiment's constraint value, never a parent measurement.")


class Feasibility(Contract):
    decision: Literal["ready", "infeasible", "framework_error"]
    summary: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)
    blockers: list[str] = Field(default_factory=list,
        description="Observed obstacles to executing this exact frozen plan. ready requires an empty list.")
    required_plan_changes: list[str] = Field(default_factory=list,
        description="Changes to frozen execution controls required before execution; "
                    "record for a later research round only. ready requires an empty list.")
    observation_issues: dict[str, str] = Field(default_factory=dict,
        description="Research observation name -> evidence-backed issue with its criterion or available evidence. These issues do not block an otherwise executable experiment; keep them separate from execution blockers.")
    blocking_evidence: list[BlockingEvidence] = Field(default_factory=list)
    method_alignment: dict[str, Any] = Field(default_factory=dict,
        description="Advisory assessment of the selected method: status consistent/mismatch/unverified, "
                    "summary and evidence file references. A mismatch is not an execution blocker. "
                    "consistent concerns the plan, not verified implementation or measured benefit.")

    @field_validator("decision", mode="before")
    @classmethod
    def historical_decision(cls, value):
        return "infeasible" if value == "revise_plan" else value

    @model_validator(mode="after")
    def unconditional_ready(self):
        if self.decision == "ready" and (self.blockers or self.required_plan_changes):
            raise PydanticCustomError("ready_with_unresolved_conditions",
                "ready requires empty blockers and required_plan_changes. Use infeasible when the frozen plan "
                "execution controls must change; use observation_issues for research criterion problems and framework_error for a verified framework fault.")
        return self


class RequestedFeasibility(Feasibility):
    """Require explicit conditions in new handoffs; old persisted reports stay readable."""
    blockers: list[str] = Field(description="List every observed blocker; explicitly [] only when none. "
        "decision=ready is invalid with any blocker. Unsupported execution controls and protocol violations "
        "are blockers. Research criterion problems belong in observation_issues.")
    required_plan_changes: list[str] = Field(description="List changes needed to the frozen execution controls; "
        "explicitly [] only when none. decision=ready requires no prior plan changes. Do not apply these changes "
        "inside the current experiment; return infeasible for a later research round.")


class CommandFailure(ValueError):
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(diagnostic.get("message", "Candidate execution failed"))


class CandidateFailure(CommandFailure):
    """Candidate code or outputs can be repaired in a fresh attempt."""


class FrameworkFailure(CommandFailure):
    """A trusted supervisor reported a runtime or evaluation protocol failure."""


class ObservationExecution(BaseModel):
    """Operational evidence; a scientific negative control can expect a failure."""
    model_config = ConfigDict(extra="forbid")
    name: str = "measurement"
    role: Literal["measurement", "negative_control"] = "measurement"
    completed: StrictBool = True
    returncode: int | None = None
    timed_out: StrictBool = False
    exception_type: str | None = None
    expected_returncode: int = 0
    expected_exception: str | None = None

    @model_validator(mode="after")
    def explicit_negative_control(self):
        if self.role != "negative_control" and (self.expected_returncode != 0 or self.expected_exception):
            raise ValueError("Expected errors must be declared as negative controls")
        return self


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    passed: StrictBool | None = None
    status: Literal["passed", "failed", "error", "unavailable"] | None = None
    summary: str = Field(min_length=1, max_length=2000)
    observations: dict = Field(min_length=1)
    executions: list[ObservationExecution] = Field(default_factory=list)

    @model_validator(mode="after")
    def classify(self):
        """Keep an unmeasurable check separate from a measured negative finding."""
        status = self.status
        explicit_executions = bool(self.executions)
        issue, executions = observer_executions(self.observations, [item.model_dump() for item in self.executions])
        self.executions = [ObservationExecution.model_validate(item) for item in executions]
        if issue:
            status = issue  # An explicit passed claim cannot hide failed execution.
        if status is None:
            reported = self.observations.get("evidence_status")
            failures = self.observations.get("failures", [])
            if reported in {"error", "unavailable"}:
                status = reported
            elif not explicit_executions and any(isinstance(value, (str, dict)) and value for key, value in self.observations.items()
                     if key == "error" or key.endswith("_error")):
                status = "error"
            elif not explicit_executions and any(isinstance(value, str) and re.match(r"^[\w.]+(?:Error|Exception):", value)
                     for value in (failures if isinstance(failures, list) else [])):
                status = "error"
            elif self.passed is not None:
                status = "passed" if self.passed else "failed"
            else:
                raise ValueError("Observation requires passed or an explicit error/unavailable status")
        if status in {"error", "unavailable"}:
            self.passed = None
        elif self.passed is not (status == "passed"):
            raise ValueError("Observation status disagrees with its passed result")
        self.status = status
        return self


def _validate_shared_files(files):
    for name, source in files.items():
        path = Path(name)
        if path.name != name or path.suffix != ".py" or not source.strip():
            raise ValueError(
                f"shared_files[{name!r}] must use a simple .py filename and nonempty Python source "
                "(not a file path); load it relative to the supplied shared_directory"
            )
    return files


class CheckProgram(Contract):
    python_source: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    contrastive: bool = True
    shared_files: dict[str, str] = Field(
        default_factory=dict, description="Simple .py filename to Python source content, not a path."
    )

    @field_validator("shared_files")
    @classmethod
    def valid_shared_files(cls, files):
        return _validate_shared_files(files)


class NamedCheckProgram(CheckProgram):
    name: str


class CheckSuite(Contract):
    programs: list[NamedCheckProgram]
    shared_files: dict[str, str] = Field(
        default_factory=dict, description="Simple .py filename to Python source; same-name definitions must agree."
    )

    @field_validator("shared_files")
    @classmethod
    def valid_shared_files(cls, files):
        return _validate_shared_files(files)

    @model_validator(mode="after")
    def distinct(self):
        if len({p.name for p in self.programs}) != len(self.programs):
            raise ValueError("Duplicate observation IDs in check suite")
        shared = dict(self.shared_files)
        for program in self.programs:
            for name, source in program.shared_files.items():
                if name in shared and shared[name] != source:
                    raise ValueError(
                        f"Conflicting shared_files[{name!r}] in program {program.name!r}; "
                        "define it once at suite level or repeat exactly the same Python source"
                    )
                shared[name] = source
        return self


class InvalidObservationPlan(InvalidProposalAction):
    """A draft asks an observer for evidence it cannot produce."""


def observation_capabilities(adapter, scenario):
    source_inputs = ["candidate_source", "parent_source", "synthetic_inputs", "parent_receipts", "parent_checkpoint"]
    capabilities = {
        "cpu_intent": {"kind": "intent", "phase": "before_training", "executor": "cpu",
            "inputs": source_inputs, "comparisons": ["invariance", "change"]},
        "cpu_mechanism": {"kind": "mechanism", "phase": "after_training", "executor": "cpu",
            "inputs": [*source_inputs, "candidate_checkpoint", "training_receipts"],
            "comparisons": ["invariance", "change"]},
    }
    provider = getattr(adapter, "observation_capabilities", None)
    supplied = provider(scenario) if callable(provider) else {}
    if capabilities.keys() & supplied.keys():
        raise ValueError("Task observation capabilities shadow shared executors")
    return {**capabilities, **supplied}


def validate_observations(details, capabilities, *, require_binding=True):
    for observation in details.observations:
        name = observation.name
        if observation.kind == "segments":
            if require_binding:
                raise InvalidObservationPlan(
                    f"{name}: segment diagnostics belong to Result Analyzer after formal scoring. "
                    "Remove this observation from execution requirements; keep the research question in the hypothesis.")
            # Historical segment questions remain readable as interpretation requests.
            # Their former required flag must not become an execution prerequisite.
            continue
        if observation.capability is None and not require_binding:
            continue  # Archived plans retain their original execution semantics.
        capability = capabilities.get(observation.capability)
        if capability is None:
            raise InvalidObservationPlan(f"{name}: select a declared observation capability")
        if capability["kind"] != observation.kind:
            raise InvalidObservationPlan(f"{name}: kind differs from capability {observation.capability}")
        if not observation.inputs or set(observation.inputs) - set(capability["inputs"]):
            raise InvalidObservationPlan(
                f"{name}: inputs unavailable in {capability['phase']}; available inputs are {capability['inputs']}")
        if observation.comparison not in capability["comparisons"]:
            raise InvalidObservationPlan(f"{name}: comparison must be one of {capability['comparisons']}")
        if observation.comparison == "change":
            parent = " ".join(observation.parent_behavior.lower().split())
            candidate = " ".join(observation.candidate_behavior.lower().split())
            if not parent or not candidate or parent == candidate:
                raise InvalidObservationPlan(f"{name}: state distinct source-grounded parent and candidate behavior")
        if capability.get("control") == "parent_ranking_control":
            control = details.parent_ranking_control
            if control is None:
                raise InvalidObservationPlan(f"{name}: declare parent_ranking_control parameters and user_count")
            if capability.get("requires_change_threshold") and control.min_changed_users is None:
                raise InvalidObservationPlan(f"{name}: declare min_changed_users in parent_ranking_control")


def execution_plan_context(plan):
    """Project the execution contract without rewriting the persisted research plan."""
    payload = plan.model_dump(mode="json")
    payload["details"]["observations"] = [
        item for item in payload["details"]["observations"] if item["kind"] != "segments"
    ]
    return payload
