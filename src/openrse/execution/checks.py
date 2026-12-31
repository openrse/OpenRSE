"""Generate, cache and execute research observations; also run researcher-pinned observers."""

from pathlib import Path, PurePosixPath, PureWindowsPath
import ast
import copy
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from openrse.contracts import ObservationSpec, ResearchFeedback
from openrse.execution.check_runner import comparison_packet
from openrse.execution.interfaces import CandidateFailure, FrameworkFailure, Observation, CheckProgram, NamedCheckProgram, CheckSuite
from openrse.execution.methods import safe_diagnostic
from openrse.runtime.budget import BudgetExceeded, child_budget
from openrse.runtime.environment import run_local_observer
from openrse.runtime.llm import ApiRequestError
from openrse.runtime.research_context import evidence_artifact_files
from openrse.runtime.research_context import research_context, check_fixture_context
from openrse.runtime.submission import DelegatedTaskError
from openrse.runtime.workspace import SOURCE_SUFFIXES, file_digest, source_digest
from openrse.workflow import InterruptedStepError, write_json


class CheckInterrupted(InterruptedStepError):
    resumable_check = True


class ResearchCheckFailure(ValueError):
    """A failed research observer, independent of candidate execution validity."""


def _unresolved(root, observation, kind, message, status="error"):
    receipt = {"name": observation.name, "kind": kind, "criterion": observation.criterion,
               "status": status, "passed": None, "summary": message,
               "evidence_level": "unverified_research_observation"}
    directory = root / observation.name
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "unresolved.json", receipt)
    return ResearchFeedback(kind=kind, summary=message, values=receipt,
                            evidence=[str(directory / "unresolved.json")])


def _shared(root, files):
    for name, code in files.items():
        path = Path(name)
        if path.name != name or path.suffix != ".py" or not code.strip():
            raise ValueError("Shared check files must be nonempty Python files with simple relative names")
    directory = root / "shared"
    directory.mkdir(exist_ok=True)
    for name, code in files.items():
        (directory / name).write_text(code, encoding="utf-8")


def _dependencies(root, program, python):
    import shutil
    from openrse.runtime.isolation import image_environment, local_runtime
    interpreter = Path(shutil.which(python) or python)
    helper = Path(__file__).with_name("check_runner.py")
    return {"program": hashlib.sha256(program.python_source.encode()).hexdigest(),
            "helper": file_digest(helper), "observer": file_digest(Path(__file__)),
            "output_contract": file_digest(Path(__file__).with_name("interfaces.py")),
            "environment": file_digest(Path(__file__).parents[1] / "runtime/environment.py"),
            "interpreter": str(interpreter.resolve()),
            "interpreter_sha256": file_digest(interpreter) if interpreter.is_file() else None,
            "runtime": local_runtime() or image_environment(),
            "shared": {p.name: file_digest(p) for p in sorted((root / "shared").glob("*.py"))}}


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _environment_identity(root, python):
    identity = _dependencies(root, CheckProgram(python_source="pass", rationale="Cache identity"), python)
    return {key: value for key, value in identity.items() if key not in {"program", "shared"}}


def _program_cache(ctx, plan, kind, observations):
    # A selected proposal retains its identity from probe to formal execution.
    identity = {"proposal": plan.proposal.proposal_id, "kind": kind,
                "repository": str(ctx.scenario.repository.resolve()), "adapter": ctx.scenario.adapter,
                "protocol": ctx.scenario.protocol_id,
                "observations": [item.model_dump(mode="json") for item in observations]}
    return ctx.run_dir / "research_check_programs" / _fingerprint(identity) / "programs.json", identity


def _portable_programs(programs, shared, run_dir):
    """A reusable program gets source paths and measured hashes only from its input."""
    run_path = str(run_dir.resolve()).replace("\\", "/").lower()
    sources = [p.python_source for p in programs] + list(shared.values())
    sources.extend(code for program in programs for code in program.shared_files.values())
    for code in sources:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            value = node.value.strip()
            normalized = value.replace("\\", "/").lower()
            if (run_path in normalized or PureWindowsPath(value).is_absolute()
                    or PurePosixPath(value).is_absolute()
                    or re.search(r"\b[0-9a-fA-F]{64}\b", value)):
                return False
    return True


def _reuse_programs(cache_path, identity, root, packets, observations, python, run_dir):
    if not cache_path.is_file():
        return False
    try:
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        content = saved["content"]
        if (saved["content_sha256"] != _fingerprint(content) or content["identity"] != identity
                or content["environment"] != _environment_identity(root, python)):
            return False
        programs = {name: CheckProgram.model_validate(value) for name, value in content["programs"].items()}
        if set(programs) != {o.name for o in observations}:
            return False
        shared = content["shared_files"]
        actual = {name: hashlib.sha256(code.encode()).hexdigest() for name, code in shared.items()}
        if actual != content["shared_sha256"] or not _portable_programs(list(programs.values()), shared, run_dir):
            return False
        if any(hashlib.sha256(program.python_source.encode()).hexdigest() != content["program_sha256"][name]
               for name, program in programs.items()):
            return False
        for observation in observations:
            if (observation.comparison is not None
                    and programs[observation.name].contrastive != (observation.comparison == "change")):
                return False
        _shared(root, shared)
    except (KeyError, TypeError, ValueError, OSError):
        return False
    for name, program in programs.items():
        write_json(root / name / "program.json", {"inputs_sha256": _fingerprint(packets[name]),
            "program": program.model_dump(mode="json"), "reused_from": str(cache_path),
            "reused_program_sha256": content["program_sha256"][name]})
    return True


def _cache_programs(cache_path, identity, root, observations, python, feedback, run_dir):
    if {item.values.get("name") for item in feedback if "dependencies" in item.values} != {o.name for o in observations}:
        return
    programs = {o.name: CheckProgram.model_validate(json.loads(
        (root / o.name / "program.json").read_text(encoding="utf-8"))["program"]) for o in observations}
    shared = {p.name: p.read_text(encoding="utf-8") for p in sorted((root / "shared").glob("*.py"))}
    if not _portable_programs(list(programs.values()), shared, run_dir):
        return
    content = {"identity": identity, "environment": _environment_identity(root, python),
               "programs": {name: value.model_dump(mode="json") for name, value in programs.items()},
               "program_sha256": {name: hashlib.sha256(value.python_source.encode()).hexdigest()
                                  for name, value in programs.items()},
               "shared_files": shared,
               "shared_sha256": {name: hashlib.sha256(code.encode()).hexdigest() for name, code in shared.items()}}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(cache_path, {"content": content, "content_sha256": _fingerprint(content)})


def _program(services, task, payload, response_type=CheckProgram):
    try:
        return services.reasoner.complete(task, payload, response_type)
    except BudgetExceeded as exc:
        ledger = getattr(getattr(services, "runner", None), "ledger", None)
        ledger = ledger or getattr(getattr(services, "jobs", None), "ledger", None)
        active = ledger.active_budget_key() if hasattr(ledger, "active_budget_key") else None
        if exc.scope == "sub_budget" and exc.budget_key == active and active and ":checker:" in active:
            raise ResearchCheckFailure("Research checker cumulative call budget exhausted; "
                                       "candidate was not retrained: " + str(exc)) from exc
        raise
    except ApiRequestError as exc:
        error = CheckInterrupted("Research checker provider interrupted; training and checks are retained")
        error.diagnostic = exc.diagnostic
        raise error from exc
    except DelegatedTaskError as exc:
        ledger = getattr(getattr(services, "runner", None), "ledger", None)
        if ledger is not None:
            ledger.check()  # Preserve an exhausted parent budget before child classification.
        handoff = exc.diagnostic.get("handoff", {})
        reason = handoff.get("stop_reason")
        if reason in {"task_call_limit", "task_cost_limit", "task_time_limit"}:
            scope = reason
            if reason == "task_call_limit" and handoff.get("step_limit", services.config.agent_step_limit) < services.config.agent_step_limit:
                scope = "completion_reserve"
            raise ResearchCheckFailure("Research checker child stopped: " + scope) from exc
        if reason in {"provider_timeout", "provider_error"} or handoff.get("provider_category"):
            error = CheckInterrupted("Research checker provider interrupted; training and checks are retained")
            error.diagnostic = safe_diagnostic(services, exc.diagnostic)
            raise error from exc
        raise ResearchCheckFailure("Research checker submission failed: " + (reason or "checker_submission")) from exc


def source_diff(parent, candidate):
    result = {}
    for name in sorted({p.relative_to(root).as_posix() for root in (parent, candidate)
                        for p in root.rglob("*") if p.is_file() and p.suffix in SOURCE_SUFFIXES
                        and not {"__pycache__", ".git"}.intersection(p.relative_to(root).parts)}):
        before = (parent / name).read_text(encoding="utf-8", errors="replace") if (parent / name).is_file() else ""
        after = (candidate / name).read_text(encoding="utf-8", errors="replace") if (candidate / name).is_file() else ""
        if before != after:
            result[name] = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                                      fromfile="parent/" + name, tofile="candidate/" + name))[:16000]
    return result


def requested_observations(plan, kind):
    selected = [o for o in plan.details.observations if o.kind == kind]
    if selected:
        return selected
    # Older/explicit plans still provide an immutable verification criterion.
    return [ObservationSpec(name=kind, kind=kind, question=plan.proposal.hypothesis,
                            criterion=plan.proposal.verification or "Verify the stated implementation using executable evidence")]


def _observer_logs(services, request, root):
    """Freeze explicit log snapshots; their location never depends on artifact layout."""
    import os
    from openrse.runtime.research_context import _log_snapshot
    model = services.config.model
    secrets = tuple(os.environ.get(name, "") for name in (model.api_key_env, model.api_base_env))
    logs = {}
    for label, source in (("candidate", request.workspace), ("parent", request.ctx.champion.artifacts.workspace)):
        logs[label] = {}
        for stage in ("training", "validation"):
            original = source.parent / stage / "command.log"
            entry = {"status": "unavailable", "reason": f"No {label} {stage} log at this observation phase"}
            logs[label][stage] = entry
            if (not original.is_file() or original.is_symlink()
                    or not original.resolve().is_relative_to(source.parent.resolve())):
                continue
            text, metadata = _log_snapshot(original, secrets)
            target = root / "command_logs" / label / stage / "command.log"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            entry.update(status="available", path=str(target.resolve()), sha256=file_digest(target),
                         source_sha256=file_digest(original), **metadata)
            entry.pop("reason")
    return logs


def _tree_manifest(directory):
    """Complete staged-tree listing with size and SHA-256 for every entry."""
    directory = Path(directory)
    entries = {}
    if directory.is_symlink():
        entries["."] = {"type": "symlink", "target": os.readlink(directory)}
    elif directory.is_dir():
        for root, dirs, names in os.walk(directory, followlinks=False):
            dirs.sort()
            names.sort()
            root_path = Path(root)
            for name in dirs + names:
                path = root_path / name
                relative = path.relative_to(directory).as_posix()
                if path.is_symlink():
                    entries[relative] = {"type": "symlink", "target": os.readlink(path)}
                elif path.is_dir():
                    entries[relative] = {"type": "dir"}
                elif path.is_file():
                    entries[relative] = {"type": "file", "size": path.stat().st_size,
                                         "sha256": file_digest(path)}
                else:
                    entries[relative] = {"type": "other"}
    elif directory.exists():
        entries["."] = {"type": "other"}
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"files": entries, "tree_sha256": digest}


def _manifest_difference(expected, actual, limit=20):
    expected_files, actual_files = expected.get("files", {}), actual.get("files", {})
    return {
        "added": sorted(set(actual_files) - set(expected_files))[:limit],
        "removed": sorted(set(expected_files) - set(actual_files))[:limit],
        "changed": sorted(name for name in set(expected_files) & set(actual_files)
                          if expected_files[name] != actual_files[name])[:limit],
    }


def _stage_artifact_view(directory, source, adapter, manifest_path):
    """Stage only allowlisted receipts/weights and persist its manifest."""
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    directory = directory.resolve()
    files = {}
    for name, path in evidence_artifact_files(source).items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "validation.npz" and hasattr(adapter, "observation_predictions"):
            adapter.observation_predictions(path, target)
        else:
            shutil.copyfile(path, target)
        files[name] = target.resolve()
    manifest = _tree_manifest(directory)
    manifest_path = Path(manifest_path).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {"schema": 1, "directory": str(directory),
        "files": manifest["files"], "tree_sha256": manifest["tree_sha256"]})
    return {"role": directory.name, "directory": directory, "files": files,
            "manifest": manifest, "manifest_path": manifest_path,
            "manifest_sha256": file_digest(manifest_path)}


def _verify_staged_view(view, phase):
    """Reject any staged addition, deletion or content change, not only raw-tree edits."""
    directory = Path(view["directory"])
    manifest_path = view.get("manifest_path")
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        if (not manifest_path.is_file()
                or file_digest(manifest_path) != view.get("manifest_sha256")):
            raise FrameworkFailure({"message": f"Staged artifact manifest changed during {phase}",
                                    "phase": phase, "role": view.get("role")})
        try:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FrameworkFailure({"message": f"Staged artifact manifest unreadable during {phase}",
                                    "phase": phase, "role": view.get("role")}) from exc
        if (saved.get("directory") != str(directory)
                or saved.get("tree_sha256") != view["manifest"]["tree_sha256"]
                or saved.get("files") != view["manifest"]["files"]):
            raise FrameworkFailure({"message": f"Staged artifact manifest differs during {phase}",
                                    "phase": phase, "role": view.get("role")})
    actual = _tree_manifest(directory)
    if actual != view["manifest"]:
        raise FrameworkFailure({"message": f"Staged artifact view changed during {phase}",
            "phase": phase, "role": view.get("role"),
            "expected_tree_sha256": view["manifest"]["tree_sha256"],
            "actual_tree_sha256": actual["tree_sha256"],
            "differences": _manifest_difference(view["manifest"], actual)})


def _verify_views(views, phase):
    for view in views.values():
        _verify_staged_view(view, phase)


def _views_from_packet(packet):
    """Best-effort view snapshot for direct callers that do not pass staged views."""
    views = {}
    for role in ("candidate", "parent"):
        raw = packet.get(role + "_artifacts")
        if not isinstance(raw, str) or not Path(raw).is_dir():
            continue
        directory = Path(raw).resolve()
        files = {}
        for name, path in (packet.get(role + "_artifact_files") or {}).items():
            try:
                resolved = Path(path).resolve()
            except (OSError, TypeError, ValueError):
                continue
            if resolved.is_file() and resolved.is_relative_to(directory):
                files[name] = resolved
        views[role] = {"role": role, "directory": directory, "files": files,
                       "manifest": _tree_manifest(directory),
                       "manifest_path": None, "manifest_sha256": None}
    return views


def _rewrite_path(value, mapping):
    if not isinstance(value, str) or not mapping:
        return value
    normalized = value.replace("\\", "/")
    for old, new in sorted(mapping.items(), key=lambda item: len(item[0]), reverse=True):
        old_normalized = old.replace("\\", "/").rstrip("/")
        if normalized == old_normalized or normalized.startswith(old_normalized + "/"):
            return new.rstrip("/") + normalized[len(old_normalized):]
    return value


def _rewrite_payload(value, mapping):
    if isinstance(value, dict):
        return {_rewrite_path(key, mapping): _rewrite_payload(item, mapping)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_payload(item, mapping) for item in value]
    return _rewrite_path(value, mapping)


def _bind_visible_path(value, role, projection):
    if not isinstance(value, str) or not value:
        return None
    try:
        resolved = Path(value).resolve()
    except (OSError, TypeError, ValueError):
        return None
    views = projection["views"]
    raw_artifacts = projection["raw_artifacts"]
    raw_sources = projection["raw_sources"]
    source_targets = projection["source_targets"]
    roles = [role] if role in views or role in raw_artifacts or role in raw_sources else list(views)
    for name in roles:
        raw = raw_artifacts.get(name)
        if raw is not None:
            try:
                raw_resolved = Path(raw).resolve()
            except (OSError, TypeError, ValueError):
                raw_resolved = None
            if raw_resolved and (resolved == raw_resolved or resolved.is_relative_to(raw_resolved)):
                relative = resolved.relative_to(raw_resolved).as_posix() if resolved != raw_resolved else ""
                view = views.get(name)
                if view is None:
                    return None
                if relative in view["files"]:
                    return str(view["files"][relative])
                if relative in ("", "."):
                    return str(view["directory"])
                return None
    for name in roles:
        raw = raw_sources.get(name)
        if raw is not None:
            try:
                raw_resolved = Path(raw).resolve()
            except (OSError, TypeError, ValueError):
                raw_resolved = None
            if raw_resolved and (resolved == raw_resolved or resolved.is_relative_to(raw_resolved)):
                relative = resolved.relative_to(raw_resolved).as_posix() if resolved != raw_resolved else ""
                base = str(source_targets.get(name, ""))
                if not base:
                    return None
                return base if relative in ("", ".") else base.rstrip("/") + "/" + relative
    return None


def _project_observed(record, role, projection):
    if not isinstance(record, dict):
        return copy.deepcopy(record)
    record = copy.deepcopy(record)
    digest_index = projection["digest_index"]
    provenance = record.get("provenance")
    retained = set()
    projected = {}
    if isinstance(provenance, dict):
        for key, entry in provenance.items():
            if not isinstance(entry, dict):
                continue
            original = entry.get("path")
            if original is None:
                continue
            mapped = _bind_visible_path(original, role, projection)
            if mapped is None:
                continue
            updated = dict(entry)
            updated["path"] = mapped
            digest = digest_index.get(mapped)
            if digest is not None:
                updated["sha256"] = digest
            projected[key] = updated
            retained.add(key)
    record["provenance"] = projected
    runtime_config = record.get("runtime_config")
    if isinstance(runtime_config, dict) and isinstance(provenance, dict):
        for key in list(runtime_config):
            if key in provenance and key not in retained:
                runtime_config.pop(key, None)
    if isinstance(provenance, dict) and "checkpoint" in provenance and "checkpoint" not in retained:
        record.pop("checkpoint_metadata", None)
    return record


def _project_execution(execution, projection):
    result = copy.deepcopy(execution)
    if not isinstance(result, dict):
        return result
    observed = result.get("observed_execution")
    if isinstance(observed, dict):
        if isinstance(observed.get("parent"), dict):
            observed["parent"] = _project_observed(observed["parent"], "parent", projection)
        if isinstance(observed.get("candidate"), dict):
            observed["candidate"] = _project_observed(observed["candidate"], "candidate", projection)
        probes = observed.get("probes")
        if isinstance(probes, dict):
            for experiment_id, record in list(probes.items()):
                probes[experiment_id] = _project_observed(record, None, projection)
    declared = result.get("declared_cli_defaults")
    if isinstance(declared, dict) and isinstance(declared.get("provenance"), dict):
        entry = declared["provenance"]
        mapped = _bind_visible_path(entry.get("path"), "parent", projection)
        if mapped is None:
            declared["provenance"] = None
        else:
            updated = dict(entry)
            updated["path"] = mapped
            digest = projection["digest_index"].get(mapped)
            if digest is not None:
                updated["sha256"] = digest
            declared["provenance"] = updated
    mapping = {}
    for name, raw in projection["raw_artifacts"].items():
        view = projection["views"].get(name)
        if raw is None or view is None:
            continue
        try:
            raw_resolved = Path(raw).resolve()
        except (OSError, TypeError, ValueError):
            continue
        mapping[str(raw_resolved)] = str(view["directory"])
        if str(raw) != str(raw_resolved):
            mapping[str(raw)] = str(view["directory"])
    for name, raw in projection["raw_sources"].items():
        target = projection["source_targets"].get(name)
        if raw is None or not target:
            continue
        try:
            raw_resolved = Path(raw).resolve()
        except (OSError, TypeError, ValueError):
            continue
        mapping[str(raw_resolved)] = str(target)
        if str(raw) != str(raw_resolved):
            mapping[str(raw)] = str(target)
    return _rewrite_payload(result, mapping)


def _project_research_context(context, projection):
    result = copy.deepcopy(context)
    if isinstance(result, dict) and isinstance(result.get("research_execution"), dict):
        result["research_execution"] = _project_execution(result["research_execution"], projection)
    return result


def _bind_packet_hashes(packet):
    """Keep artifact_sha256 keys bound to the currently declared visible artifact dirs."""
    roots = []
    for key in ("candidate_artifacts", "parent_artifacts"):
        value = packet.get(key)
        if isinstance(value, str):
            try:
                roots.append(Path(value).resolve())
            except (OSError, TypeError, ValueError):
                continue
    hashes = packet.get("artifact_sha256")
    if not roots or not isinstance(hashes, dict):
        return
    bound = {}
    for key, digest in hashes.items():
        try:
            resolved = Path(key).resolve()
        except (OSError, TypeError, ValueError):
            continue
        if any(resolved == root or resolved.is_relative_to(root) for root in roots):
            bound[str(resolved)] = digest
    packet["artifact_sha256"] = bound


def _run_check(services, request, directory, script, packet, program, *, views=None):
    try:
        compile(script.read_text(encoding="utf-8"), str(script), "exec")
        for shared in Path(packet["shared_directory"]).glob("*.py"):
            compile(shared.read_text(encoding="utf-8"), str(shared), "exec")
    except SyntaxError as exc:
        raise ValueError(f"Checker compilation failed: {exc}") from exc
    active_views = views if views is not None else _views_from_packet(packet)
    if active_views:
        _verify_views(active_views, "before_controls")
    records = []
    for label in (["candidate", "parent_control"] if program.contrastive else ["candidate"]):
        if active_views:
            _verify_views(active_views, f"before_{label}_control")
        current = comparison_packet(packet, label)
        _bind_packet_hashes(current)
        input_path = directory / (label + ".input.json")
        write_json(input_path, current)
        ledger = getattr(services.jobs, "ledger", None)
        timeout = min(120, ledger.remaining_seconds()) if ledger else 120
        if timeout <= 0:
            from openrse.runtime.budget import BudgetExceeded
            raise BudgetExceeded("Deadline before research observation")
        if request.ctx.scenario.docker_source:
            from openrse.runtime.isolation import Mount, run_isolated
            mounts = [Mount(script, "/check.py"), Mount(input_path, "/check-input.json")]
            mounts.extend([Mount(Path(current["check_helper"]), "/check_runner.py"),
                           Mount(Path(current["shared_directory"]), "/check_shared")])
            current.update(check_helper="/check_runner.py", shared_directory="/check_shared")
            current["command_logs"] = {label: {stage: dict(entry) for stage, entry in stages.items()}
                                       for label, stages in current.get("command_logs", {}).items()}
            for role, stages in current["command_logs"].items():
                for stage, entry in stages.items():
                    if entry.get("status") == "available":
                        guest = f"/command_logs/{role}/{stage}.log"
                        mounts.append(Mount(Path(entry["path"]), guest))
                        entry["path"] = guest
            local_roots = {}
            for key in ("candidate_source", "parent_source", "candidate_artifacts", "parent_artifacts"):
                host = Path(current[key])
                local_roots[key] = host
                if host.is_dir():
                    mounts.append(Mount(host, "/" + key))
                if key.endswith("_artifacts"):
                    field = key.removesuffix("_artifacts") + "_artifact_files"
                    current[field] = {name: "/" + key + "/" + Path(path).relative_to(host).as_posix()
                                      for name, path in current[field].items()}
                current[key] = "/" + key
            # Bind every visible path in controls to the same guest projections, including
            # execution provenance and artifact_sha256 keys (not only the four top keys).
            hashes = current.get("artifact_sha256")
            if isinstance(hashes, dict):
                rewritten_hashes = {}
                for path_key, digest in hashes.items():
                    try:
                        resolved_path = Path(path_key).resolve()
                    except (OSError, TypeError, ValueError):
                        continue
                    for key in ("candidate_artifacts", "parent_artifacts"):
                        host = local_roots[key]
                        try:
                            resolved_host = host.resolve()
                        except (OSError, TypeError, ValueError):
                            continue
                        if resolved_path == resolved_host or resolved_path.is_relative_to(resolved_host):
                            relative = (resolved_path.relative_to(resolved_host).as_posix()
                                        if resolved_path != resolved_host else "")
                            guest = "/" + key + ("/" + relative if relative else "")
                            rewritten_hashes[guest] = digest
                current["artifact_sha256"] = rewritten_hashes
            mapping = {}
            for key in ("candidate_artifacts", "parent_artifacts",
                        "candidate_source", "parent_source"):
                host = local_roots[key]
                try:
                    resolved_host = host.resolve()
                except (OSError, TypeError, ValueError):
                    continue
                mapping.setdefault(str(resolved_host), "/" + key)
                mapping.setdefault(str(host), "/" + key)
            current = _rewrite_payload(current, mapping)
            write_json(input_path, current)
            response = run_isolated(["python", "-B", "/check.py", "/check-input.json"], mounts,
                                    cwd="/tmp", gpu=False, timeout=timeout, capture_output=True, check=False)
        else:
            response = run_local_observer(request.ctx.scenario.python, [script.resolve(), input_path.resolve()],
                                          directory, timeout, gpu=False)
        if active_views:
            _verify_views(active_views, f"after_{label}_control")
        (directory / (label + ".log")).write_text(response.stdout + "\n" + response.stderr, encoding="utf-8")
        if response.returncode or len(response.stdout) > 65536:
            raise ValueError(f"Observation process failed ({response.returncode}): {response.stderr[-4000:]}")
        measured = Observation.model_validate_json(response.stdout).model_dump()
        records.append({"control": label, **measured, "input_sha256": file_digest(input_path)})
    if active_views:
        _verify_views(active_views, "after_controls")
    return records


def verify_research(services, request, kind):
    ledger = getattr(getattr(services, "runner", None), "ledger", None)
    ledger = ledger or getattr(getattr(services, "jobs", None), "ledger", None)
    key = f"checker:{request.plan.experiment_id}:{kind}"
    scope_key = None
    try:
        with child_budget(ledger, key, max_calls=services.config.budget.observation_max_calls):
            scope_key = ledger.active_budget_key() if hasattr(ledger, "active_budget_key") else key
            return _verify_research(services, request, kind)
    except BudgetExceeded as exc:
        if exc.scope != "sub_budget" or getattr(exc, "budget_key", None) != scope_key:
            raise
        root = request.directory / "research_checks" / kind
        return [_unresolved(root, observation, kind, "Research checker cumulative call budget exhausted; "
                            "candidate was not retrained: " + str(exc))
                for observation in requested_observations(request.plan, kind)]


def _verify_research(services, request, kind):
    if request.plan.kind == "baseline":
        return []
    from openrse.execution.interfaces import observation_capabilities, validate_observations
    capabilities = observation_capabilities(services.adapter, request.ctx.scenario)
    validate_observations(request.plan.details, capabilities, require_binding=False)
    observations = [o for o in requested_observations(request.plan, kind)
                    if o.capability is None or capabilities[o.capability]["executor"] == "cpu"]
    if not observations:
        return []
    ctx, plan = request.ctx, request.plan
    parent = ctx.champion.artifacts.workspace
    candidate = request.workspace
    root = request.directory / "research_checks" / kind
    root.mkdir(parents=True, exist_ok=True)
    issues = getattr(services, "store", None)
    issues = issues.get("research_observation_issues:" + plan.experiment_id, {}) if issues else {}
    feedback = []
    artifacts = getattr(request, "artifacts", None) or request.directory / "artifacts"
    parent_artifacts = parent.parent / "artifacts"
    if not parent_artifacts.is_dir() and ctx.champion.artifacts.files:
        import os
        parent_artifacts = Path(os.path.commonpath([str(p.parent) for p in ctx.champion.artifacts.files.values()]))
    before = {"candidate": source_digest(candidate), "parent": source_digest(parent)}
    artifact_views = root / "artifact_views"
    manifests_dir = artifact_views / "manifests"
    candidate_view = _stage_artifact_view(artifact_views / "candidate", artifacts,
                                          services.adapter, manifests_dir / "candidate.json")
    candidate_view["role"] = "candidate"
    parent_view = _stage_artifact_view(artifact_views / "parent", parent_artifacts,
                                       services.adapter, manifests_dir / "parent.json")
    parent_view["role"] = "parent"
    views = {"candidate": candidate_view, "parent": parent_view}
    candidate_files, parent_files = candidate_view["files"], parent_view["files"]
    _verify_views(views, "after_staging")
    def artifact_hashes():
        return {str(p): file_digest(p) for base in (artifacts, parent_artifacts)
                if base.is_dir() for p in base.rglob("*") if p.is_file()}
    frozen_artifacts = artifact_hashes()
    visible_artifacts = {str(view["files"][name]): view["manifest"]["files"][name]["sha256"]
                         for view in views.values() for name in view["files"]}
    raw_artifacts = {"candidate": artifacts, "parent": parent_artifacts}
    raw_sources = {"candidate": candidate, "parent": parent}
    source_targets = {"candidate": str(candidate.resolve()), "parent": str(parent.resolve())}
    projection = {"views": views, "raw_artifacts": raw_artifacts, "raw_sources": raw_sources,
                  "source_targets": source_targets, "digest_index": visible_artifacts}
    differences = source_diff(parent, candidate)
    from openrse.runtime.research_context import execution_evidence
    execution = execution_evidence(services, ctx, plan, candidate_artifacts=artifacts,
                                  selected_probe_id=plan.probe_experiment_id)
    execution = _project_execution(execution, projection)
    if not differences and not execution["changed"]:
        raise CandidateFailure({"message": "Research verification requires an actual candidate source change"})
    if len({o.name for o in observations}) != len(observations):
        raise ValueError("Duplicate frozen observation IDs")
    _shared(root, {})
    command_logs = _observer_logs(services, request, root)
    log_hashes = {entry["path"]: entry["sha256"] for stages in command_logs.values()
                  for entry in stages.values() if entry.get("status") == "available"}
    store = getattr(services, "store", None)
    fixture = store.get("check_fixtures:" + str(request.directory.resolve()), {}) if store else {}
    packets = {}
    for observation in observations:
        directory = root / observation.name
        directory.mkdir(exist_ok=True)
        from openrse.execution.interfaces import execution_plan_context
        packet = {"observation": observation.model_dump(mode="json"), "plan": execution_plan_context(plan),
                  "phase": "before_training" if kind == "intent" else "after_training",
                  "observer_environment": {"device": "cpu", "task_data_environment": False},
                  "advisories": [{"observation": observation.name, "message": issues[observation.name],
                       "assessed_source_sha256": fixture.get("analyzed_source_sha256"),
                       "current_source_sha256": before["candidate"],
                       "instruction": "Repository analysis advisory; assess against the current implementation and evidence. "
                                      "This is not an unavailable/failed verdict and does not waive the frozen criterion."}]
                       if observation.name in issues else [],
                  "command_logs": command_logs,
                  "parameter_observation_protocol": {
                      "requested": "requested_execution is the plan, not proof that a parameter was consumed.",
                      "observed": "Use observed_execution candidate/parent cli_parameters, optimizer_first_steps, "
                                  "training and runtime_config with their provenance. Each is labeled by its actual source.",
                      "unknown": "Missing observed fields are unknown; CLI defaults and recorded_settings are not "
                                 "runtime optimizer or model participation evidence.",
                      "contrast": "control_role identifies the measured subject. frozen_target_execution retains "
                                  "the candidate's requested target for BOTH controls. candidate_execution and "
                                  "observed_execution.candidate describe the current subject, which becomes the parent "
                                  "in parent_control. Compare its measured values against the SAME frozen target. "
                                  "A parent without a requested override can still have measured default values. "
                                  "If those values differ from the target, report passed=false/status=failed, a valid "
                                  "negative control. Absence of an override alone is neither failure nor unavailable; "
                                  "genuinely missing execution evidence remains unavailable. Never manufacture defaults.",
                      "execution": "A CPU parameter observation can inspect the actual bound argv and optimizer-step "
                                   "receipts without reconstructing or running a synthetic training pipeline. "
                                   "Use the hash-bound execution facts and optimizer_first_steps for parameters/budgets; "
                                   "do not build CSV/SHIM fixtures or call the training entrypoint for these observations. "
                                   "A requested mechanism forward/intervention can still run bounded CPU measurement.",
                      "logs": "Read command_logs[role][stage].path or check_helper.command_log(packet, role, stage); "
                              "never infer logs from an artifacts directory.",
                      "outcomes": "Report unexpected process/forward exceptions in top-level executions using "
                                  "check_helper.execution_record. A failed measurement cannot pass by falling back to "
                                  "static code facts. Declare deliberate expected failures as negative_control records.",
                  },
                  "candidate_source": str(candidate.resolve()), "parent_source": str(parent.resolve()),
                  "candidate_artifacts": str(candidate_view["directory"]),
                  "parent_artifacts": str(parent_view["directory"]),
                  "candidate_artifact_files": {name: str(path) for name, path in candidate_files.items()},
                  "parent_artifact_files": {name: str(path) for name, path in parent_files.items()},
                  "source_sha256": before, "artifact_sha256": visible_artifacts,
                   **execution,
                  "check_helper": str(Path(__file__).with_name("check_runner.py").resolve()),
                  "shared_directory": str((root / "shared").resolve())}
        packets[observation.name] = comparison_packet(packet)
    missing = [o for o in observations if not (root / o.name / "program.json").exists()]
    _verify_views(views, "before_generation")
    cache_path, cache_identity = _program_cache(ctx, plan, kind, observations)
    if len(missing) == len(observations) and _reuse_programs(cache_path, cache_identity, root, packets,
                                                          observations, ctx.scenario.python, ctx.run_dir):
        _verify_views(views, "after_program_reuse")
        missing = []
    if missing:
        projected_context = _project_research_context(
            research_context(services, ctx, plan, candidate_artifacts=artifacts,
                             selected_probe_id=plan.probe_experiment_id), projection)
        payload = {"research_context": projected_context,
            "observation_output_schema": Observation.model_json_schema(),
            "prior_checks": check_fixture_context(services, request),
            "input": packets[missing[0].name], "inputs": {o.name: packets[o.name] for o in missing},
            "source_diff": differences, "required_ids": [o.name for o in missing],
            "previous_failure": json.loads((root / "generation-interrupted.json").read_text(encoding="utf-8"))
                if (root / "generation-interrupted.json").is_file() else None,
            "instructions": (
                "Generate one CheckSuite covering EXACTLY required_ids, with independent programs and optional shared_files. "
                "Each program accepts one JSON path in sys.argv[1] and prints exactly one JSON object: passed (bool), "
                "summary (str), observations (nonempty measured dict), with optional status=passed/failed/error/unavailable. "
                "Scientific negative outcomes are failed; execution exceptions are error, and missing evidence is unavailable. "
                "For subprocesses or forward interventions include top-level executions records from "
                "check_helper.execution_record; never report passed after the required measurement failed. "
                "Expected exceptions must be explicit negative_control records with expected_exception/expected_returncode. "
                "Start CPU child processes with sys.executable; take paths from packet maps rather than hardcoding "
                "an absolute interpreter, run or attempt path. "
                "Keep every frozen question and criterion unchanged. "
                "Share synthetic fixtures/model-loading code as simple .py shared_files; load these and check_helper by "
                "absolute path from the input with importlib.util.spec_from_file_location. Python runs with -I; "
                "OpenRSE is not installed in the task interpreter. No network/GPU/task data environment is available. "
                "For parameter intent use parameter_observation_protocol and the actual bound execution facts; "
                "do not reconstruct a synthetic training pipeline merely to recheck argv or optimizer receipts. "
                "For source behavior intent, execute the actual candidate with small CPU synthetic inputs before training; "
                "no candidate checkpoint exists yet. For mechanism, bind bounded forwards/interventions to the actual "
                "checkpoint and training receipts. Use the explicit candidate/parent_artifact_files maps. "
                "Read training logs only through command_logs[role][stage].path, never artifacts/logs. "
                "Repository advisories describe prior concerns, not verdicts: measure the current implementation. "
                "Do not train or modify source/artifacts. Diff or compilation alone cannot establish behavior. "
                "For bound observations, comparison=change requires contrastive=true and comparison=invariance requires false. "
                "For archived unbound observations use contrastive=true when the parent should fail the same test; "
                "false only for a justified invariance. "
                "Missing evidence is passed=false with observations.evidence_status='unavailable'. "
                "Read all source/artifact paths, hashes, execution parameters and resource budgets from the input. "
                "Never embed this run/attempt's absolute paths or source/artifact hashes: the same checker will be "
                "re-executed with new source, parameters and checkpoints on another attempt or formal run. "
                "Before submission, validate in the exact CPU observer environment using "
                "taskPython -I -B <input.check_helper> --check <your-script> <evidence/input.json> "
                "--name OBS_ID --shared-directory <submission/shared>; it unwraps payload.inputs[OBS_ID] and "
                "uses the formal observer's environment. Prefer this entry point instead of exploring framework internals. "
                "For contrastive checks also self-test with --control parent_control. Use frozen_target_execution "
                "as the unchanged requested target, never recompute the expected target from the swapped subject. "
                "Preserve the observation criterion even if it conflicts with zero initialization or warmup semantics; "
                "measure the stated behavior or report the contradiction, never substitute peak for first-step. "
                "Read candidate_execution for effective injected parameters; constructor defaults alone are insufficient. "
                "A synthetic shim cannot establish actual training-budget consumption. "
                "Reuse supplied source-bound self-check fixtures when useful, but independently test their assertions; "
                "an earlier agent's passed claim is not evidence. Do not search other runs or root directories.")}
        _verify_views(views, "before_generation_call")
        try:
            try:
                suite = _program(services, "resolve_" + kind + "_check", payload, CheckSuite)
            finally:
                _verify_views(views, "after_generation_call")
        except CheckInterrupted as exc:
            write_json(root / "generation-interrupted.json", exc.diagnostic)
            raise
        except FrameworkFailure:
            raise
        except (ResearchCheckFailure, ValueError) as exc:
            return feedback + [_unresolved(root, o, kind, str(exc)) for o in observations]
        # Single-program offline clients remain readable; real typed submissions use CheckSuite.
        if isinstance(suite, CheckProgram) and len(missing) == 1:
            suite = CheckSuite(programs=[NamedCheckProgram(name=missing[0].name, **suite.model_dump())])
        if {p.name for p in suite.programs} != {o.name for o in missing}:
            return feedback + [_unresolved(root, o, kind, "Check suite did not cover exactly the missing frozen IDs")
                               for o in observations]
        try:
            _shared(root, suite.shared_files)
            for named in suite.programs:
                _shared(root, named.shared_files)
        except ValueError as exc:
            return feedback + [_unresolved(root, o, kind, str(exc)) for o in observations]
        for named in suite.programs:
            program = CheckProgram.model_validate(named.model_dump(exclude={"name"}))
            observation = next(o for o in missing if o.name == named.name)
            if observation.comparison is not None:
                program = program.model_copy(update={"contrastive": observation.comparison == "change"})
            _shared(root, program.shared_files)
            inputs = hashlib.sha256(json.dumps(packets[named.name], sort_keys=True).encode()).hexdigest()
            write_json(root / named.name / "program.json", {"inputs_sha256": inputs, "program": program.model_dump(mode="json")})
    for observation in observations:
        directory, packet = root / observation.name, packets[observation.name]
        inputs = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        program_file = directory / "program.json"
        repair_number = 0
        if program_file.exists():
            saved = json.loads(program_file.read_text(encoding="utf-8"))
            if saved["inputs_sha256"] != inputs:
                raise ValueError("Research check inputs changed in an existing attempt")
            program = CheckProgram.model_validate(saved["program"])
            repair_number = saved.get("repair_number", 0)
        else:
            raise ValueError("Missing persisted check program after suite generation")
        if observation.comparison is not None and program.contrastive != (observation.comparison == "change"):
            raise FrameworkFailure({"message": "Checker changed the frozen comparison mode", "check": observation.name})
        cached_path = directory / "receipt.json"
        dependencies = _dependencies(root, program, ctx.scenario.python)
        if cached_path.is_file():
            _verify_views(views, f"before_cached_{observation.name}")
            cached = json.loads(cached_path.read_text(encoding="utf-8"))
            cached_script = directory / f"checker-{repair_number}" / "check.py"
            if (cached.get("inputs_sha256") == inputs and cached.get("dependencies") == dependencies
                    and cached.get("criterion") == observation.criterion
                    and cached.get("artifact_sha256") == visible_artifacts
                    and saved.get("receipt_sha256") == file_digest(cached_path)
                    and cached_script.is_file() and file_digest(cached_script) == cached.get("script_sha256")):
                _verify_views(views, f"after_cached_{observation.name}")
                feedback.append(ResearchFeedback(kind=kind, summary=cached["records"][0]["summary"],
                    values=cached, evidence=[str(cached_path)]))
                continue
        while True:
            attempt_dir = directory / f"checker-{repair_number}"
            attempt_dir.mkdir(exist_ok=True)
            script = attempt_dir / "check.py"
            script.write_text(program.python_source, encoding="utf-8")
            dependency_identity = _dependencies(root, program, ctx.scenario.python)
            try:
                _verify_views(views, f"before_controls_{observation.name}")
                records = _run_check(services, request, attempt_dir, script, packet, program, views=views)
                _verify_views(views, f"after_controls_{observation.name}")
                write_json(attempt_dir / "records.json", records)
                errors = [record["summary"] for record in records if record.get("status") == "error"]
                if errors:
                    raise ResearchCheckFailure("Checker reported an execution error: " + "; ".join(errors)[:4000])
            except FrameworkFailure:
                raise
            except (ValueError, subprocess.TimeoutExpired) as exc:
                diagnostic = safe_diagnostic(services, {"message": "Checker execution failed", "reason": str(exc)[:5000]})
                write_json(attempt_dir / "failure.json", diagnostic)
                if repair_number >= 2:
                    feedback.append(_unresolved(root, observation, kind,
                        "Research checker failed after two script repairs; candidate was not retrained: " + str(exc)[:1000]))
                    records = None
                    break
            else:
                break
            finally:
                _verify_views(views, f"finalize_attempt_{observation.name}")
                if dependency_identity != _dependencies(root, program, ctx.scenario.python):
                    raise FrameworkFailure({"message": "Research observation changed its check dependencies"})
                if before != {"candidate": source_digest(candidate), "parent": source_digest(parent)}:
                    raise FrameworkFailure({"message": "Research observation changed source"})
                if frozen_artifacts != artifact_hashes():
                    raise FrameworkFailure({"message": "Research observation changed measured artifacts"})
                if any(not Path(path).is_file() or file_digest(Path(path)) != digest for path, digest in log_hashes.items()):
                    raise FrameworkFailure({"message": "Research observation changed its bound command log snapshot"})
            # Repair the observer against the same immutable candidate and criterion.
            # A valid passed=false result never enters this branch.
            _verify_views(views, f"before_repair_{observation.name}")
            try:
                try:
                    repaired = _program(services, "repair_" + kind + "_check", {
                    "input": packet, "program": program.model_dump(mode="json"), "failure": diagnostic,
                    "observation_output_schema": Observation.model_json_schema(),
                    "instructions": "Repair only the checker execution error. Keep the original frozen question, criterion, "
                        "contrastive control, and candidate artifacts unchanged. Do not alter or retrain the candidate; "
                        "do not weaken the assertion to obtain success. Use the same single JSON output contract. "
                        "Use the supplied check_helper --check entry point with the current payload input and shared_directory "
                        "to reproduce the formal CPU observer environment. Read paths, hashes and execution settings from "
                        "the input instead of binding this attempt's absolute paths or hashes."})
                finally:
                    _verify_views(views, f"after_repair_{observation.name}")
            except FrameworkFailure:
                raise
            except (ResearchCheckFailure, ValueError) as exc:
                feedback.append(_unresolved(root, observation, kind, str(exc)))
                records = None
                break
            if observation.comparison is not None:
                repaired = repaired.model_copy(update={"contrastive": observation.comparison == "change"})
            if repaired.contrastive != program.contrastive:
                raise FrameworkFailure({"message": "Checker repair attempted to change its frozen contrastive control"})
            try:
                _shared(root, repaired.shared_files)
            except ValueError as exc:
                feedback.append(_unresolved(root, observation, kind, str(exc)))
                records = None
                break
            program = repaired
            repair_number += 1
            write_json(program_file, {"inputs_sha256": inputs, "repair_number": repair_number,
                                      "program": program.model_dump(mode="json")})
        if records is None:
            continue
        unresolved_status = next((r["status"] for r in records if r.get("status") in {"error", "unavailable"}), None)
        passed = None if unresolved_status else records[0]["passed"] and (not program.contrastive or not records[1]["passed"])
        _verify_views(views, f"before_receipt_{observation.name}")
        receipt = {"name": observation.name, "kind": kind, "criterion": observation.criterion,
                   "passed": passed, "status": unresolved_status or ("passed" if passed else "failed"),
                   "script_sha256": file_digest(script), "source": before,
                   "inputs_sha256": inputs, "artifact_sha256": visible_artifacts, "checker_repairs": repair_number,
                   "rationale": program.rationale, "records": records,
                   "program_reused_from": saved.get("reused_from"),
                   "evidence_level": "agent_designed_executable_observation",
                   "dependencies": _dependencies(root, program, ctx.scenario.python)}
        write_json(directory / "receipt.json", receipt)
        write_json(program_file, {"inputs_sha256": inputs, "repair_number": repair_number,
            "program": program.model_dump(mode="json"), "receipt_sha256": file_digest(directory / "receipt.json")})
        _verify_views(views, f"after_receipt_{observation.name}")
        feedback.append(ResearchFeedback(kind=kind, summary=records[0]["summary"], values=receipt,
                                        evidence=[str(directory / "receipt.json"), str(script)]))
    # A repair may change a shared fixture used by an earlier successful item.
    # Re-execute affected receipts; keep every already-generated program.
    if any(item.values.get("dependencies") != _dependencies(root,
            CheckProgram.model_validate(json.loads((root / item.values["name"] / "program.json").read_text(encoding="utf-8"))["program"]),
             ctx.scenario.python) for item in feedback if "dependencies" in item.values):
        _verify_views(views, "before_shared_reexecution")
        return _verify_research(services, request, kind)
    _verify_views(views, "before_acceptance")
    _cache_programs(cache_path, cache_identity, root, observations, ctx.scenario.python, feedback, ctx.run_dir)
    _verify_views(views, "after_acceptance")
    return feedback


def _source(check, repository):
    path = check.script
    if path.suffix != ".py" or not path.is_file() or path.resolve().is_relative_to(repository.resolve()):
        raise ValueError(f"Observer {check.name} requires a researcher-owned Python file outside the candidate repository")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != check.sha256:
        raise ValueError(f"Observer {check.name} source differs from its pinned SHA-256")
    return data


def validate_observers(scenario):
    if scenario.behavior_checks and scenario.source_mode != "source":
        raise ValueError("Independent behavior observations require source mode")
    for check in scenario.behavior_checks:
        _source(check, scenario.repository)


def _observation_mounts(directory, guest, adapter, output):
    from openrse.runtime.isolation import Mount
    # Observer scripts can load candidate modules. Give them predictions and model
    # products individually, keeping the controller's labels outside that process.
    mounts = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or (path.suffix not in {".pt", ".pth", ".ckpt", ".safetensors"}
                                  and path.name not in {"checkpoint.npz", "validation.npz"}):
            continue
        destination = f"{guest}/{path.relative_to(directory).as_posix()}"
        if path.name == "validation.npz" and hasattr(adapter, "observation_predictions"):
            path = adapter.observation_predictions(path, output / (guest.lstrip("/") + "-blind.npz"))
        mounts.append(Mount(path, destination))
    return mounts


def verify_observations(scenario, record, plan, measurement):
    receipts = record.evidence.get("behavior_checks", [])
    if len(receipts) != len(scenario.behavior_checks):
        raise ValueError("Cached observation set differs from the required checks")
    for check, receipt in zip(scenario.behavior_checks, receipts, strict=True):
        directory = record.workspace.parent / "observers" / check.name
        payload = directory / "input.json"
        packet = json.loads(payload.read_text(encoding="utf-8"))
        if (receipt != json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
                or receipt["name"] != check.name or receipt["required"] != check.required
                or receipt["sha256"] != check.sha256 or file_digest(directory / "observer.py") != check.sha256
                or receipt["input_sha256"] != file_digest(payload) or packet["experiment_id"] != plan.experiment_id
                or packet["attempt"] != record.number or packet["goal"] != scenario.goal
                or packet["measurement"] != measurement or (check.required and receipt["passed"] is not True)):
            raise ValueError("Cached behavior observation differs from the frozen experiment")


def observe(ctx, plan, attempt, location, measurement, parent, ledger, *, adapter=None):
    from openrse.runtime.isolation import Mount, run_isolated
    if adapter is None:
        from openrse.tasks import get_adapter
        adapter = get_adapter(ctx.scenario.adapter)

    for name, path in ctx.champion.artifacts.files.items():
        if file_digest(path) != ctx.champion.artifacts.hashes[name]:
            raise ValueError("Parent artifacts changed before the independent observation")
    receipts = []
    for check in ctx.scenario.behavior_checks:
        data = _source(check, ctx.scenario.repository)
        directory = location / "observers" / check.name
        directory.mkdir(parents=True, exist_ok=True)
        script = directory / "observer.py"
        if script.exists() and script.read_bytes() != data:
            raise ValueError(f"Archived observer {check.name} changed after configuration")
        script.write_bytes(data)
        packet = {"experiment_id": plan.experiment_id, "attempt": attempt, "goal": ctx.scenario.goal,
                  "protocol": plan.protocol_id, "parent_id": plan.parent_id, "measurement": measurement,
                  "candidate_source": "/candidate", "parent_source": "/parent",
                  "candidate_artifacts": "/artifacts", "parent_artifacts": "/parent-artifacts",
                  "parent_hashes": ctx.champion.artifacts.hashes}
        input_path = directory / "input.json"
        mounts = [Mount(script, "/observer.py"), Mount(input_path, "/input.json"),
                  Mount(location / "workspace", "/candidate"), Mount(parent, "/parent"),
                  *_observation_mounts(location / "artifacts", "/artifacts", adapter, directory),
                  *_observation_mounts(parent.parent / "artifacts", "/parent-artifacts", adapter, directory)]
        remaining = ledger.remaining_seconds() if ledger else check.timeout_seconds
        if remaining <= 0 or (ctx.run_dir / "cancel.requested").exists():
            raise BudgetExceeded("Stopped before the independent observation")
        try:
            timeout = min(check.timeout_seconds, remaining)
            if ctx.scenario.docker_source:
                write_json(input_path, packet)
                response = run_isolated(["python", "-I", "/observer.py", "/input.json"], mounts,
                                        cwd="/tmp", gpu=check.gpu, timeout=timeout,
                                        capture_output=True, check=False)
            else:
                from openrse.runtime.environment import run_local_observer
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    view = Path(tmp).resolve()
                    for key in ("candidate_source", "parent_source", "candidate_artifacts", "parent_artifacts"):
                        target = view / packet[key].lstrip("/")
                        target.mkdir()
                        packet[key] = str(target)
                    for mount in mounts[2:]:
                        target = view / mount.guest.lstrip("/")
                        if mount.host.is_dir():
                            shutil.copytree(mount.host, target, dirs_exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(mount.host, target)
                    write_json(input_path, packet)
                    response = run_local_observer(ctx.scenario.python, [script.resolve(), input_path.resolve()],
                                                  view, timeout, gpu=check.gpu)
        except subprocess.TimeoutExpired as exc:
            if ledger and ledger.remaining_seconds() <= 0:
                raise BudgetExceeded("Run wall-time budget exhausted during independent observation") from exc
            raise ValueError(f"Independent observer {check.name} exceeded its time limit") from exc
        if response.returncode or len(response.stdout) > 65536:
            raise ValueError(f"Independent observer {check.name} failed to produce a valid response (exit {response.returncode})")
        try:
            result = Observation.model_validate_json(response.stdout).model_dump()
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Independent observer {check.name} returned invalid observations") from exc
        receipt = {"name": check.name, "sha256": check.sha256, "required": check.required,
                   "input_sha256": file_digest(input_path)} | result
        write_json(directory / "receipt.json", receipt)
        receipts.append(receipt)
    return receipts
