"""Execution repository method implementations."""
from pathlib import Path
from pydantic import Field, create_model, model_validator
from pydantic_core import PydanticCustomError
from typing import Literal
import json
import re
from openrse.contracts import AgentTask, AgentTaskResult
from openrse.execution.interfaces import RepositoryInput
from openrse.execution.interfaces import BlockingEvidence, Feasibility, RequestedFeasibility
from openrse.execution.interfaces import execution_plan_context
from openrse.methods import MethodServices
from openrse.proposal.methods import planning_requirements
from openrse.runtime.research_context import execution_context
from openrse.runtime.workspace import SOURCE_SUFFIXES, source_digest, file_digest
from openrse.execution.methods.common import agent_limits, task_context


class AnalyzeRepositoryMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: RepositoryInput) -> AgentTaskResult:
        if request.plan.kind == "baseline":
            return AgentTaskResult(task_id=f"{request.plan.experiment_id}-analyze", status="success",
                                   summary="Unchanged baseline; no repository subagent required.")
        services, ctx, plan = self.services, request.ctx, request.plan
        if plan.probe_experiment_id:
            # ExecutionModule._probe_source has validated the measured source,
            # parent, protocol, artifacts and effective research parameters.
            raw = services.store.get("result:" + plan.probe_experiment_id)
            if (not raw or raw.get("status") != "success" or raw.get("kind") != "probe"
                    or source_digest(request.workspace) != plan.probe_code_version
                    or raw.get("code_version") != plan.probe_code_version):
                raise ValueError("Selected probe source is not a matching measured implementation")
            files = sorted(p.relative_to(request.workspace).as_posix()
                           for p in request.workspace.rglob("*")
                           if p.is_file() and p.suffix in SOURCE_SUFFIXES
                           and "__pycache__" not in p.parts)
            if not files:
                raise ValueError("Selected probe has no source evidence")
            issues = services.store.get("research_observation_issues:" + plan.probe_experiment_id, {})
            return AgentTaskResult(task_id=request.task_id, status="success",
                summary="Reused the validated source and execution evidence of the measured probe.",
                diagnostics={"calls": 0, "reused_probe": plan.probe_experiment_id},
                data={"files": files[:1], "artifacts": [], "probe_observation_issues": issues, "result": {
                    "decision": "ready", "summary": "Measured source reused; formal training will run independently.",
                    "evidence": files[:1], "blockers": [], "required_plan_changes": [],
                    "method_alignment": services.store.get("method_alignment:" + plan.probe_experiment_id, {}),
                    "observation_issues": {}}})
        from openrse.runtime.research_context import experiment_context
        purpose = experiment_context(services, ctx, plan.kind, plan.details.execution)
        response = (requested_feasibility(purpose, request.workspace, request.output_dir)
                    if ctx.scenario.source_mode == "source" else None)
        outcome = services.runner.run(AgentTask(task_id=request.task_id, role="repo_analyzer",
            goal=("Inspect the repository against the frozen plan and supplied experiment_purpose. "
                  "Return evidence-grounded execution feasibility and method alignment under the repository-analysis "
                  "role instructions. Preserve source and plan." + (
                  " Review the evidence from the interrupted analysis, check only the unresolved point and submit."
                  if request.previous_failure else "")),
            workspace=request.workspace, output_dir=request.output_dir,
            response_type=response,
            **agent_limits(services, ctx.scenario, analyze=True, retry=request.attempt_number > 1,
                           needs_implementation=not plan.probe_experiment_id, request=request),
            context=execution_context(services, request, {"proposal": plan.proposal.model_dump(mode="json"),
                     "previous_analysis_failure": request.previous_failure,
                     "required_feasibility_schema_in_data_result": response.model_json_schema() if response else None,
                     "experiment_purpose": purpose,
                     "method_requirements": planning_requirements(services.config.methods.build_plan),
                     "task": task_context(services, ctx.scenario),
                     "research_goal": ctx.scenario.goal, "plan": execution_plan_context(plan),
                     "task_python": "python" if ctx.scenario.docker_source else ctx.scenario.python.replace("\\", "/"),
                     "constraints": list(dict.fromkeys([*ctx.scenario.constraints, *plan.constraints])),
                     "memories": [m.model_dump(mode="json") for m in ctx.memories]})))
        if outcome.status == "success" and response is not None:
            # Custom runners must cross the same request-bound gate as native submission.
            response.model_validate(outcome.data.get("result"))
        return outcome


def _evidence_file(name, workspace, output_dir):
    """Resolve a proof under the submitted source/output roots, including guest aliases."""
    if not isinstance(name, str) or not name or len(name) > 1024 or "\x00" in name:
        return None
    name = re.sub(r":\d+(?:-\d+)?$", "", name).replace("\\", "/")
    workspace, output_dir = Path(workspace), Path(output_dir)
    if name.startswith("/workspace/"):
        candidates = [(workspace, name[len("/workspace/"):])]
    elif name.startswith("/submission/"):
        relative = name[len("/submission/"):]
        candidates = [(output_dir, relative), (output_dir / "submission", relative)]
    else:
        candidates = [(root, name) for root in (workspace, output_dir, output_dir / "submission")]
    for root, value in candidates:
        if ".." in Path(value).parts:
            continue
        path = Path(value) if Path(value).is_absolute() else root / value
        try:
            resolved, boundary = path.resolve(strict=True), root.resolve(strict=True)
            if not resolved.is_relative_to(boundary) or not path.is_file():
                continue
            # Do not follow a proof through a symbolic link or Windows junction.
            relative = path.absolute().relative_to(root.absolute())
            current = root
            for part in ("", *relative.parts):
                current = current / part
                info = current.lstat()
                if current.is_symlink() or getattr(info, "st_file_attributes", 0) & 1024:
                    break
            else:
                return resolved
        except (ValueError, OSError, RuntimeError):
            continue
    return None


def checked_alignment(method, report, workspace, output_dir):
    """Ground optional method feedback without adding an execution gate."""

    record = alignment_record(method, report.method_alignment)
    references, unresolved = {}, []
    for name in record["evidence"]:
        path = _evidence_file(name, workspace, output_dir)
        if path is None:
            unresolved.append(name)
        else:
            references[str(path)] = file_digest(path)
    if unresolved:
        record["status"] = "unverified"
        record["unresolved_evidence"] = unresolved
    record["verified_references"] = references
    return record


def requested_feasibility(packet, workspace, output_dir):
    """Bind new negative decisions to this experiment's hard constraints and proof files."""
    constraints = packet["hard_constraints"]
    fields = {}
    if constraints:
        fields["constraint_id"] = (Literal[tuple(constraints)],
            Field(description="Choose an experiment_purpose.hard_constraints ID; research gains and parent step counts are not hard constraints."))
    proof_type = create_model("BoundBlockingEvidence", __base__=BlockingEvidence, **fields)

    @model_validator(mode="after")
    def grounded_blockers(self):
        if self.decision == "ready":
            if self.blocking_evidence:
                raise PydanticCustomError("ready_with_blocking_evidence",
                    "ready must have no blocking_evidence; research limitations belong in observation_issues")
            return self
        if not self.blockers or {p.blocker_index for p in self.blocking_evidence} != set(range(len(self.blockers))):
            raise PydanticCustomError("unbound_execution_blocker",
                "Every blocker needs blocking_evidence with its zero-based blocker_index and an actual hard constraint. "
                "Comparison limitations and uncertain metric gains belong in observation_issues, not blockers.")
        for proof in self.blocking_evidence:
            constraint = constraints.get(proof.constraint_id)
            if constraint is None:
                raise PydanticCustomError("unknown_hard_constraint",
                    "Bind each blocker to an ID from experiment_purpose.hard_constraints")
            if proof.constraint_id.startswith("execution."):
                expected = json.dumps(constraint["value"], sort_keys=True, allow_nan=False)
                try:
                    actual = json.dumps(proof.requested_value, sort_keys=True, allow_nan=False)
                except (ValueError, TypeError):
                    actual = None
                if "requested_value" not in proof.model_fields_set or actual != expected:
                    raise PydanticCustomError("wrong_execution_constraint_value",
                        "requested_value must equal this experiment's hard constraint value. "
                        "A parent measurement is not the current execution requirement; an upper bound is not a minimum step count.")
            if any(_evidence_file(name, workspace, output_dir) is None for name in proof.evidence):
                raise PydanticCustomError("missing_blocker_evidence",
                    "Every blocking_evidence reference must be an existing file inside this workspace or delegated output directory. "
                    "Write a local reproducible check artifact for missing inputs or environment failures.")
        return self

    return create_model("ExperimentFeasibility", __base__=RequestedFeasibility,
        __validators__={"grounded_blockers": grounded_blockers},
        blocking_evidence=(list[proof_type], Field(default_factory=list,
            description="For infeasible/framework_error, bind every blocker_index to a hard constraint and existing proof files. "
                "For ready, use []. Keep scientific limitations in observation_issues.")))


def feasibility(result, required=False):
    data = result.data
    details = data.get("details") or {}
    report = data.get("result")
    if report is None:
        report = details.get("feasibility")
    if report is not None:
        # New typed handoffs are authoritative. A stale legacy annotation must
        # not override a validated ready decision or bypass blocker grounding.
        return Feasibility.model_validate(report)
    finding = details.get("blocking_finding")
    if finding:
        return Feasibility(decision="infeasible", summary=str(finding)[:3000],
                           evidence=data.get("references") or [str(result.trajectory or result.task_id)])
    if required:
        return Feasibility.model_validate(None)
    return None


def checked_references(result, report, workspace, output_dir):
    """Resolve submitted evidence under its declared root before accepting a blocking decision."""
    references = {}
    groups = ((workspace, result.data.get("files", [])), (output_dir, result.data.get("artifacts", [])),
              (workspace, report.evidence))
    for root, names in groups:
        for name in names:
            if not isinstance(name, str) or len(name) > 1024 or "\x00" in name:
                continue
            name = re.sub(r":\d+(?:-\d+)?$", "", name)
            if Path(name).is_absolute() or ".." in Path(name).parts or ":" in name:
                continue
            try:
                path = (root / name).resolve()
                valid = path.is_relative_to(root.resolve()) and path.is_file() and not (root / name).is_symlink()
            except (ValueError, OSError):
                continue
            if valid:
                references[str(path)] = file_digest(path)
    for proof in report.blocking_evidence:
        for name in proof.evidence:
            path = _evidence_file(name, workspace, output_dir)
            if path is None:
                raise ValueError("Bound blocking evidence is missing or outside the submitted roots.")
            references[str(path)] = file_digest(path)
    if not references:
        raise ValueError("Repository decision lacks a verifiable source file or local check artifact.")
    return references


def alignment_record(method, assessment=None):
    """Keep an optional Agent assessment separate from measured behavioral validation."""
    assessment = assessment if isinstance(assessment, dict) else {}
    status = assessment.get("status", "unverified")
    evidence = assessment.get("evidence", [])
    if not isinstance(status, str) or status not in {"consistent", "mismatch", "unverified"}:
        status = "unverified"
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        evidence = []
    evidence = [item for item in evidence if item.strip()]
    if not evidence:
        status = "unverified"
    return {"method": planning_requirements(method)["method"], "status": status,
            "summary": str(assessment.get("summary", "Method alignment was not established.")),
            "evidence": evidence, "evidence_level": "repository_assessment_not_behavior_verification"}
