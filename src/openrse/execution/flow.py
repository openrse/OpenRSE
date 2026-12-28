"""The fixed execution workflow; method selection is delegated to typed steps."""

from pathlib import Path
import json
import re
from openrse.contracts import ArtifactBundle, ExecutionAttempt, ExperimentPlan, ExperimentResult, ResearchContext, ResultAnalysis
from openrse.execution.interfaces import AnalysisInput, EvaluationInput, ImplementationInput, RepositoryInput, TrainingInput
from openrse.execution.interfaces import CandidateFailure, FrameworkFailure
from openrse.execution.methods import checked_references, feasibility, safe_diagnostic
from openrse.execution.steps import AnalyzeRepositoryStep, AnalyzeResultStep, EvaluateStep, ImplementAndCheckStep, RunTrainingStep, validate_required_artifacts
from openrse.methods import MethodRegistry, MethodServices
from openrse.runtime.budget import BudgetExceeded
from openrse.runtime.jobs import InterruptedJobError
from openrse.runtime.research_context import execution_evidence
from openrse.runtime.submission import DelegatedBudgetExceeded, DelegatedTaskError
from openrse.runtime.workspace import EXCLUDED_DIRECTORIES, EXCLUDED_SUFFIXES, copy_workspace, file_digest, source_digest
from openrse.workflow import InterruptedStepError, write_json


def _safe_identifier(value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value.endswith("."):
        raise ValueError("Experiment and round identifiers must be safe path segments.")


def _location(plan: ExperimentPlan, ctx: ResearchContext) -> tuple[Path, str]:
    _safe_identifier(plan.experiment_id)
    _safe_identifier(plan.round_id)
    if ctx.round_id != plan.round_id:
        raise ValueError("Experiment round must match its research context.")
    if ctx.scenario.protocol_id != plan.protocol_id:
        raise ValueError("Experiment protocol must match its scenario.")
    if plan.kind != "baseline" and plan.parent_id != (
            ctx.champion.experiment_id if ctx.champion else None):
        raise ValueError("Experiment parent must match the research context's Champion.")
    root = ctx.run_dir / "rounds" / ctx.round_id
    canonical = (plan.kind == "formal" and plan.experiment_id == f"exp-{ctx.round_id}") or (
        plan.kind == "baseline" and plan.experiment_id == "baseline" and ctx.round_id == "000")
    directory = root if canonical else root / "experiments" / plan.experiment_id
    if not directory.resolve().is_relative_to((ctx.run_dir / "rounds").resolve()):
        raise ValueError("Experiment directory must stay inside the run directory.")
    return directory, ctx.round_id if canonical else f"{ctx.round_id}:{plan.experiment_id}"


def _artifact_files(artifacts: Path) -> dict[str, Path]:
    files = {}
    root = artifacts.resolve()
    for path in sorted(artifacts.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Experiment artifacts must not contain symbolic links.")
        if path.is_file():
            relative = path.relative_to(artifacts)
            # Preserve the original flat artifact keys; include directories where needed.
            name = relative.stem if len(relative.parts) == 1 else relative.as_posix()
            if name in files:
                name = relative.as_posix()
            if name in files:
                raise ValueError("Experiment artifact identifiers must be unique.")
            files[name] = path
    return files


def _file_hashes(files: dict[str, Path]) -> dict[str, str]:
    return {name: file_digest(path) for name, path in files.items()}


def _source_files(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): file_digest(path) for path in root.rglob("*")
            if path.is_file() and not path.is_symlink() and path.suffix not in EXCLUDED_SUFFIXES
            and not EXCLUDED_DIRECTORIES.intersection(path.relative_to(root).parts)}


class ExecutionModule:
    def __init__(self, services: MethodServices, registry: MethodRegistry):
        self.services, self.store = services, services.store
        self.repository = AnalyzeRepositoryStep(services, registry)
        self.implementation = ImplementAndCheckStep(services, registry)
        self.training = RunTrainingStep(services, registry)
        self.evaluation = EvaluateStep(services, registry)
        self.analysis = AnalyzeResultStep(services, registry)

    def _cached(self, raw: dict, plan: ExperimentPlan, workspace: Path, artifacts: Path,
                scope: str) -> ExperimentResult:
        if raw.get("status") == "success":
            # Validate raw values before ExperimentResult can coerce booleans to floats.
            self.evaluation.output_adapter.validate_python(raw.get("metrics"))
        result = ExperimentResult.model_validate(raw)
        if (result.experiment_id, result.round_id, result.kind, result.protocol_id) != (
                plan.experiment_id, plan.round_id, plan.kind, plan.protocol_id):
            raise ValueError("Cached experiment identity, kind or protocol does not match the requested plan.")
        for index, record in enumerate(result.attempts, 1):
            root = workspace.parent if index == 1 else workspace.parent / "attempts" / str(index)
            if record.number != index or record.workspace.resolve() != (root / "workspace").resolve():
                raise ValueError("Cached attempt workspace or sequence changed.")
            if record.code_version and source_digest(record.workspace) != record.code_version:
                raise ValueError("Cached attempt source changed after execution.")
            if (record.outcome == "repair" and record.evidence.get("artifact_hashes", {})
                    != _file_hashes(_artifact_files(root / "artifacts"))):
                raise ValueError("Cached failed-attempt artifacts changed after execution.")
        number = result.attempts[-1].number if result.attempts else 1
        attempt_scope = scope
        if number > 1:
            directory = workspace.parent / "attempts" / str(number)
            workspace, artifacts = directory / "workspace", directory / "artifacts"
            attempt_scope = f"{scope}::attempt-{number}"
        if result.artifacts.workspace.resolve() != workspace.resolve():
            raise ValueError("Cached experiment belongs to another workspace.")
        for stage in (self.repository, self.implementation, self.training, self.evaluation, self.analysis):
            step_scope = (result.attempts[-1].evidence.get("repository_scope", scope)
                          if stage is self.repository and result.attempts else
                          scope if stage is self.repository else attempt_scope)
            saved = self.store.get(f"step:{step_scope}:{stage.name}")
            if saved is not None and saved.get("method") != stage.identity:
                raise ValueError("Cached experiment used different method implementations.")
            if stage is self.analysis and result.analysis_status != "complete":
                continue
            if result.status == "success" and (saved is None or saved.get("status") != "success"):
                raise ValueError("Cached experiment has incomplete execution checkpoints.")
        if result.status == "success":
            if (not result.checks_passed or not result.code_version
                    or source_digest(workspace) != result.code_version):
                raise ValueError("Cached experiment source no longer matches its evaluated code version.")
            validate_required_artifacts(self.services.adapter, artifacts)
            files = _artifact_files(artifacts)
            if result.artifacts.files != files or result.artifacts.hashes != _file_hashes(files):
                raise ValueError("Cached experiment artifacts changed after evaluation.")
            if result.evaluated_code_version:
                frozen = self.store.get(f"measurement:{plan.experiment_id}:{number}")
                if (not frozen or frozen["candidate"] != result.evaluated_code_version
                        or frozen["parent"] != result.parent_code_version or frozen["protocol"] != plan.protocol_id
                        or frozen["hashes"] != result.artifacts.hashes or frozen["metrics"] != result.metrics
                        or result.evaluated_code_version != result.code_version
                        or result.metrics != self.store.get(f"step:{attempt_scope}:evaluate")["output"]):
                    raise ValueError("Cached measurement disagrees with independent evaluation.")
                if plan.kind == "formal" and self.services.config.scenario.behavior_checks:
                    from openrse.execution.checks import verify_observations
                    verify_observations(self.services.config.scenario, result.attempts[-1], plan, frozen)
            # Cached models may have been written without the strict evaluation boundary.
            self.evaluation.output_adapter.validate_python(result.metrics)
            if self.services.config.scenario.metric not in result.metrics:
                raise ValueError("Cached experiment is missing the primary metric.")
        return result

    def _probe_source(self, plan: ExperimentPlan, ctx: ResearchContext, parent_version: str) -> Path:
        if (not plan.probe_experiment_id or not plan.probe_code_version or plan.kind != "formal"
                or ctx.scenario.source_mode != "source" or self.services.config.probe_selection != "implementation"):
            raise ValueError("Selected probe implementation requires a source-mode formal implementation selection.")
        _safe_identifier(plan.probe_experiment_id)
        raw_plan = self.store.get(f"execution_plan:{plan.probe_experiment_id}")
        raw_result = self.store.get(f"result:{plan.probe_experiment_id}")
        if not raw_plan or not raw_result:
            raise ValueError("Selected probe lacks a persisted plan and result.")
        probe = ExperimentPlan.model_validate(raw_plan)
        if (probe.experiment_id != plan.probe_experiment_id or probe.kind != "probe" or probe.round_id != plan.round_id
                or probe.protocol_id != plan.protocol_id or probe.parent_id != plan.parent_id or probe.proposal != plan.proposal):
            raise ValueError("Selected probe belongs to a different plan, proposal, round, parent or protocol.")
        probe_settings = execution_evidence(self.services, ctx, probe)["candidate_execution"]
        formal_settings = execution_evidence(self.services, ctx, plan)["candidate_execution"]
        if probe_settings != formal_settings:
            raise ValueError("Formal research settings differ from the selected measured probe.")
        location, scope = _location(probe, ctx)
        result = self._cached(raw_result, probe, location / "workspace", location / "artifacts", scope)
        if (result.disposition != "measured" or result.status != "success" or result.parent_code_version != parent_version
                or result.evaluated_code_version != plan.probe_code_version or result.code_version != plan.probe_code_version):
            raise ValueError("Selected probe has no matching measured candidate source.")
        return result.artifacts.workspace

    def run(self, plan: ExperimentPlan, ctx: ResearchContext) -> ExperimentResult:
        """Run one candidate, including isolated probes supplied by a future selector."""
        directory, scope = _location(plan, ctx)
        workspace, artifacts = directory / "workspace", directory / "artifacts"
        key = f"result:{plan.experiment_id}"
        cached = self.store.get(key)
        plan_key = f"execution_plan:{plan.experiment_id}"
        identity = plan.model_dump(mode="json")
        original = self.store.get(plan_key)
        if original is not None and ExperimentPlan.model_validate(original).model_dump(mode="json") != identity:
            raise ValueError("ExperimentPlan changed for an existing experiment ID; use a new ID.")
        if original is None and cached is not None:
            raise InterruptedStepError("Cached experiment lacks its original plan; start a new run.")
        self.store.put_once(plan_key, identity)
        if cached is not None:
            result = self._cached(cached, plan, workspace, artifacts, scope)
            if not (directory / "result.json").is_file():
                write_json(directory / "result.json", result)
            return result
        directory.mkdir(parents=True, exist_ok=True)
        parent = (ctx.champion.artifacts.workspace if ctx.champion and plan.kind != "baseline"
                  else ctx.scenario.repository)
        source_mode = ctx.scenario.source_mode == "source"
        limit = self.services.config.max_execution_attempts if source_mode and plan.kind != "baseline" else 1
        parent_version = source_digest(parent)
        if ctx.champion and plan.kind != "baseline" and parent_version != ctx.champion.code_version:
            raise ValueError("Parent candidate source changed after evaluation.")
        parent_files = _source_files(parent) if source_mode else {}
        attempts, feedback = [], None
        seed, seed_version = parent, parent_version
        selected_probe = bool(plan.probe_experiment_id or plan.probe_code_version)
        if selected_probe:
            limit = 1
        interrupted = None
        for number in range(1, limit + 1):
            location = directory if number == 1 else directory / "attempts" / str(number)
            attempt_scope = scope if number == 1 else f"{scope}::attempt-{number}"
            workspace, artifacts = location / "workspace", location / "artifacts"
            attempt_key = f"execution_attempt:{plan.experiment_id}:{number}"
            saved = self.store.get(attempt_key)
            if saved and saved["outcome"] == "repair":
                record = ExecutionAttempt.model_validate(saved)
                if record.workspace != workspace or source_digest(workspace) != record.code_version:
                    raise InterruptedStepError("Failed source changed before repair could resume.")
                attempts.append(record)
                seed, seed_version = workspace, record.code_version
                feedback = record.evidence
                continue
            location.mkdir(parents=True, exist_ok=True)
            artifacts.mkdir(exist_ok=True)
            checked, metrics, analysis = False, {}, None
            error, analysis_status = None, "unavailable"
            previous = attempts[-1] if attempts else None
            analysis_number = (number if previous and previous.stage == "analyze_repository" else
                               previous.evidence.get("analysis_attempt", 1) if previous else 1)
            repo_dir = directory if analysis_number == 1 else directory / "attempts" / str(analysis_number)
            repo_scope = scope if analysis_number == 1 else f"{scope}::attempt-{analysis_number}"
            repo_logs = repo_dir / "agents" / "analyze"
            stage, outcome = "analyze_repository", "failed"
            evidence = {"repository_scope": repo_scope, "analysis_attempt": analysis_number}
            try:
                if selected_probe:
                    seed = self._probe_source(plan, ctx, parent_version)
                    seed_version = plan.probe_code_version
                    evidence["selected_probe"] = {"experiment_id": plan.probe_experiment_id, "code_version": seed_version}
                if not workspace.exists():
                    if source_digest(seed) != seed_version:
                        raise InterruptedStepError("Attempt source changed before workspace creation.")
                    copy_workspace(seed, workspace)
                fresh_analysis = self.store.get(f"step:{repo_scope}:analyze_repository") is None
                prior_analysis = previous.evidence.get("failure") if previous and previous.stage == "analyze_repository" else None
                repository = self.repository.run(RepositoryInput(ctx, plan, repo_dir / "workspace",
                    repo_logs, analysis_number, prior_analysis), scope_id=repo_scope)
                if fresh_analysis and source_digest(workspace) != seed_version:
                    raise ValueError("Repository analysis changed the initial candidate source.")
                evidence["repository"] = {"task_id": repository.task_id,
                    "trajectory": str(repository.trajectory) if repository.trajectory else None,
                    "logs": str(repo_logs)}
                report = feasibility(repository, required=source_mode and plan.kind != "baseline")
                if report and (source_mode or report.decision != "ready"):
                    try:
                        evidence["verified_references"] = checked_references(repository, report,
                            repo_dir / "workspace", repo_logs)
                        self.store.set("repository_evidence:" + repository.task_id, {
                            "source_sha256": source_digest(repo_dir / "workspace"),
                            "references": evidence["verified_references"]})
                    except ValueError as exc:
                        if report.decision != "ready":
                            raise
                        raise CandidateFailure({"message": str(exc)}) from exc
                if report and getattr(report, "observation_issues", None):
                    self.store.set("research_observation_issues:" + plan.experiment_id, report.observation_issues)
                    evidence["observation_issues"] = report.observation_issues
                if report and source_mode and plan.kind != "baseline":
                    from openrse.execution.methods import checked_alignment
                    alignment = checked_alignment(self.services.config.methods.build_plan, report,
                                                  repo_dir / "workspace", repo_logs)
                    self.store.set("method_alignment:" + plan.experiment_id, alignment)
                    evidence["method_alignment"] = alignment
                if report and report.decision != "ready":
                    outcome = report.decision
                    evidence.update(safe_diagnostic(self.services, report.model_dump(mode="json")))
                    error = evidence["summary"]
                else:
                    stage = "implement_and_check"
                    self.store.set("check_fixtures:" + str(location.resolve()), {
                        "analyzed_source_sha256": source_digest(repo_dir / "workspace"),
                        "references": evidence.get("verified_references", {})})
                    implementation = self.implementation.run(ImplementationInput(ctx, plan, workspace,
                        location, repository, feedback, number), scope_id=attempt_scope)
                    checked = True
                    code_version = implementation.code_version
                    if selected_probe and code_version != seed_version:
                        raise ValueError("Formal implementation differs from the selected measured probe.")
                    evidence["implementation"] = implementation.model_dump(mode="json")
                    intervention = execution_evidence(self.services, ctx, plan)
                    evidence["research_execution"] = intervention
                    if (source_mode and plan.kind != "baseline" and code_version == parent_version
                            and not intervention["changed"]):
                        raise CandidateFailure({"message": "The implementation leaves parent source and research execution unchanged."})
                    stage = "run_training"
                    binding = {"candidate": code_version, "parent": parent_version, "protocol": plan.protocol_id,
                               "research_execution": intervention,
                               "methods": [step.identity for step in (self.implementation, self.training, self.evaluation)]}
                    binding_key = f"execution_binding:{plan.experiment_id}:{number}"
                    if self.store.get(binding_key) not in (None, binding):
                        raise InterruptedStepError("Attempt inputs changed since the original job submission.")
                    self.store.put_once(binding_key, binding)
                    training = self.training.run(TrainingInput(ctx, plan, workspace, artifacts, location),
                                                 scope_id=attempt_scope)
                    evidence["training"] = training.model_dump(mode="json")
                    # Bind inference to the products that existed when training completed. On
                    # recovery a cached training step may already have later prediction files.
                    training_key = f"training_artifacts:{plan.experiment_id}:{number}"
                    trained = self.store.get(training_key)
                    if trained is None:
                        trained = {p.relative_to(artifacts).as_posix(): file_digest(p)
                                   for p in _artifact_files(artifacts).values()}
                        self.store.put_once(training_key, trained)
                    else:
                        for relative, digest in trained.items():
                            path = artifacts / relative
                            if (not path.resolve().is_relative_to(artifacts.resolve()) or path.is_symlink()
                                    or not path.is_file() or file_digest(path) != digest):
                                raise InterruptedStepError("Previously trained artifacts changed before inference.")
                    evidence["training_artifacts"] = trained
                    stage = "evaluate"
                    metrics = self.evaluation.run(EvaluationInput(ctx, plan, workspace, artifacts, location),
                                                  scope_id=attempt_scope)
                    if source_digest(workspace) != code_version:
                        raise ValueError("Source changed during training/evaluation.")
                    for relative, digest in trained.items():
                        if file_digest(artifacts / relative) != digest:
                            raise ValueError("An output frozen after training changed during evaluation.")
                    # Freeze before interpretation so diagnostics cannot alter the measured evidence.
                    files = _artifact_files(artifacts)
                    hashes = _file_hashes(files)
                    evidence["artifact_hashes"] = hashes
                    measurement = {**binding, "hashes": hashes, "metrics": metrics}
                    measurement_key = f"measurement:{plan.experiment_id}:{number}"
                    if self.store.get(measurement_key) not in (None, measurement):
                        raise InterruptedStepError("Frozen measurement differs from current evidence.")
                    self.store.put_once(measurement_key, measurement)
                    write_json(location / "measurement.json", measurement)
                    if plan.kind == "formal" and ctx.scenario.behavior_checks:
                        from openrse.execution.checks import observe
                        observers = observe(ctx, plan, number, location, measurement, parent,
                                            getattr(self.services.jobs, "ledger", None), adapter=self.services.adapter)
                        evidence["behavior_checks"] = observers
                        failures = [item for item in observers if item["required"] and not item["passed"]]
                        if failures:
                            evidence["raw_metrics"] = metrics
                            checked = False
                            raise CandidateFailure({"message": "Required behavior was not observed",
                                "observations": [{"name": item["name"], "summary": item["summary"]}
                                                 for item in failures]})
                    outcome, stage = "measured", "analyze_result"
                    try:
                        analysis = self.analysis.run(AnalysisInput(ctx, plan, metrics, artifacts, evidence),
                                                     scope_id=attempt_scope)
                        analysis_status = "complete"
                    except BudgetExceeded as exc:
                        # Independent measurements still reach the controller's promotion boundary.
                        evidence["interpretation_stop"] = str(exc)
                    except InterruptedStepError:
                        receipt = self.store.get(f"step:{attempt_scope}:analyze_result")
                        if not receipt or receipt.get("method") != self.analysis.identity:
                            raise
                        # An unfinished provider call has an unknown outcome; never replay it.
                        evidence["interpretation_stop"] = "Interrupted interpretation after independent evaluation"
                    except Exception:
                        analysis_status = "failed"
                    if source_digest(workspace) != code_version or _file_hashes(_artifact_files(artifacts)) != hashes:
                        outcome = "framework_error"
                        raise ValueError("Frozen evaluation evidence changed during analysis.")
            except (InterruptedStepError, InterruptedJobError):
                raise
            except BudgetExceeded as exc:
                interrupted = exc
                error = str(exc)
                ledger = getattr(self.services.jobs, "ledger", None)
                shared_cancel = getattr(ledger, "cancel_path", None)
                cancelled = (exc.scope == "cancelled" or (ctx.run_dir / "cancel.requested").exists()
                             or (shared_cancel is not None and shared_cancel.exists()))
                outcome = "cancelled" if cancelled else "budget_exhausted"
                exc.scope = "cancelled" if cancelled else exc.scope
                evidence["budget_scope"] = exc.scope
                evidence["budget_key"] = exc.budget_key
                if isinstance(exc, DelegatedBudgetExceeded):
                    evidence["failure"] = safe_diagnostic(self.services, exc.diagnostic)
            except (CandidateFailure, FrameworkFailure, DelegatedTaskError) as exc:
                diagnostic = safe_diagnostic(self.services, exc.diagnostic)
                evidence["failure"] = diagnostic
                error = diagnostic.get("message") or str(exc)
                if diagnostic.get("excerpt"):
                    error += "\n" + diagnostic["excerpt"][-1500:]
                runtime_failure = diagnostic.get("handoff", {}).get("termination") == "runtime_error"
                if runtime_failure or isinstance(exc, FrameworkFailure):
                    outcome = "framework_error"
                elif selected_probe and isinstance(exc, CandidateFailure):
                    outcome = "failed"
                else:
                    runner_budget = getattr(self.services.runner, "ledger", None)
                    exhausted = diagnostic.get("handoff", {}).get("stop_reason") == "task_call_limit"
                    if (source_mode and not selected_probe and stage == "analyze_repository"
                            and (number < limit or exhausted) and runner_budget is not None
                            and runner_budget.remaining_calls() < 2):
                        local_key = getattr(runner_budget, "active_budget_key", lambda: None)()
                        interrupted = BudgetExceeded("Insufficient model calls to retry repository analysis and implement the plan",
                            scope="sub_budget" if local_key else "completion_reserve", budget_key=local_key)
                        evidence["budget_scope"] = interrupted.scope
                        evidence["budget_key"] = interrupted.budget_key
                        evidence["retry_stop"] = str(interrupted)
                        outcome = "budget_exhausted"
                    elif number < limit:
                        outcome = "repair"
            except Exception as exc:
                if isinstance(exc, (ValueError, OSError)):
                    error = safe_diagnostic(self.services, f"{type(exc).__name__}: {exc}")[:2000]
                else:
                    error = f"{type(exc).__name__}; inspect step records, command logs and trajectories."
                outcome = "framework_error"
            failure = evidence.get("failure", {})
            commit = location / "training.commit.json"
            if commit.is_file():
                evidence["training_progress"] = {
                    "training": "complete", "commit": str(commit),
                    "required_checks": {o.name: ("complete" if (location / "research_checks" / o.kind / o.name / "receipt.json").is_file()
                        else "pending") for o in plan.details.observations if o.required and o.kind == "mechanism"},
                    "formal_evaluation": "complete" if outcome == "measured" else "pending"}
            if stage == "analyze_repository" and "handoff" in failure:
                trajectory = repo_logs / "trajectory.json"
                if trajectory.is_file():
                    try:
                        trace = json.loads(trajectory.read_text(encoding="utf-8"))
                        replies = [m for m in trace.get("messages", []) if m.get("role") == "tool"]
                        failure["last_checks"] = safe_diagnostic(self.services,
                            [str(m.get("content", ""))[:900] for m in replies[-4:]])
                    except (OSError, ValueError):
                        pass
            try:
                code_version = source_digest(workspace) if workspace.is_dir() else ""
                files = _artifact_files(artifacts)
                hashes = _file_hashes(files)
            except (ValueError, OSError) as exc:
                files, hashes, code_version = {}, {}, ""
                error, outcome = f"Invalid experiment evidence ({type(exc).__name__}).", "framework_error"
            if outcome in {"repair", "failed"} and attempts and stage == attempts[-1].stage and code_version == attempts[-1].code_version:
                previous = attempts[-1].evidence.get("failure", {})
                current = evidence.get("failure", {})
                if all(previous.get(k) == current.get(k) for k in ("message", "exit_code", "excerpt", "handoff", "last_checks")):
                    outcome = "failed"
            if source_mode and code_version:
                candidate_files = _source_files(workspace)
                evidence["source_changes"] = {name: {"before": parent_files.get(name), "after": candidate_files.get(name)}
                    for name in sorted(parent_files.keys() | candidate_files.keys())
                    if parent_files.get(name) != candidate_files.get(name)}
            evidence.update(stage=stage, workspace=str(workspace), code_version=code_version,
                            parent_code_version=parent_version, input_code_version=seed_version,
                            artifact_hashes=hashes, agent_logs=str(location / "agents"))
            ledger = getattr(self.services.jobs, "ledger", None)
            if ledger is not None:
                evidence["budget"] = {"remaining_seconds": ledger.remaining_seconds(),
                    "remaining_calls": ledger.remaining_calls()}
            record = ExecutionAttempt(number=number, stage=stage, outcome=outcome, workspace=workspace,
                                      code_version=code_version, evidence=evidence)
            write_json(location / "attempt.json", record)
            attempts.append(record)
            if outcome == "repair":
                self.store.set(attempt_key, record.model_dump(mode="json"))
                seed, seed_version, feedback = workspace, code_version, evidence
                continue
            if outcome != "measured":
                metrics = {}
                analysis = ResultAnalysis(summary="Experiment ended before a valid measurement.")
                for step in (self.repository, self.implementation, self.training, self.evaluation, self.analysis):
                    if self.store.get(f"step:{attempt_scope}:{step.name}") is None and step.name != "analyze_repository":
                        self.store.record_step(ctx.round_id, step.name, "skipped", {"reason": error, "scope_id": attempt_scope})
            elif analysis is None:
                analysis = ResultAnalysis(summary="Measured successfully; interpretation unavailable.")
            result = ExperimentResult(experiment_id=plan.experiment_id, round_id=ctx.round_id, kind=plan.kind,
                status="success" if outcome == "measured" else "failed", protocol_id=plan.protocol_id,
                checks_passed=checked, metrics=metrics, artifacts=ArtifactBundle(workspace=workspace, files=files,
                    hashes=hashes), code_version=code_version, parent_code_version=parent_version,
                evaluated_code_version=code_version if outcome == "measured" else "", analysis_status=analysis_status,
                analysis=analysis, error=error, stage=stage, disposition=outcome, attempts=attempts)
            with self.store.connection:
                self.store._set(attempt_key, record.model_dump(mode="json"))
                self.store._set(key, result.model_dump(mode="json"))
            write_json(directory / "result.json", result)
            if interrupted:
                raise interrupted
            return result
        raise InterruptedStepError("Attempt history does not contain a terminal execution decision.")
