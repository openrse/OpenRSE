"""Connect TIGER's immutable data/checkpoint to the existing execution steps."""

import ast
import hashlib
import json
import math
from pathlib import Path

from openrse.contracts import CommandSpec
from openrse.runtime.context import source_snapshot
from openrse.tasks.autorse.source import allowed
from openrse.tasks.autorse.execution import execution_protocol_id, read_request, resolve_execution, validate_execution_receipt
from openrse.runtime.workspace import SOURCE_SUFFIXES, source_digest
from .protocol import file_hash, input_fingerprint, load_manifest, protocol_id


EDITABLE = {"evaluate.py": "recommend", "upstream/genrec/modules/t5.py": "_beam_search"}


def protected_source(text, name):
    tree = ast.parse(text)
    matches = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one editable function: {name}")
    node = matches[0]
    signature = ast.dump(node.args)
    lines = text.splitlines(keepends=True)
    # Preserve the header, decorators and every byte outside the function body.
    first = node.body[0].lineno - 1
    return "".join(lines[:first]) + "<EDITABLE BODY>\n" + "".join(lines[node.end_lineno:]), signature


class TigerTaskAdapter:
    default_device = "gpu:0"
    trusted_failure_codes = True
    supports_source_research = True
    default_training_mode = "fixed_checkpoint"
    observation_view_type = "hstu"  # Shared Beauty public-feature schema.

    def segment_program(self):
        from openrse.tasks.autorse.segment_groups import segment_program
        return segment_program(self.observation_view_type)

    @staticmethod
    def score(predictions, truth):
        """Apply the same TIGER metric aggregation to a validated diagnostic subset."""
        import numpy as np
        from .protocol import rank_metrics
        with np.load(predictions, allow_pickle=False) as p, np.load(truth, allow_pickle=False) as t:
            users, labels, top = t["user_ids"], t["target_items"], p["top_items"]
            if (users.ndim != 1 or not len(users) or len(np.unique(users)) != len(users)
                    or not np.array_equal(p["user_ids"], users) or labels.shape != users.shape
                    or top.shape != (len(users), 10) or top.dtype.kind not in "iu"):
                raise ValueError("TIGER diagnostic sample identities or rankings differ")
            metadata = Path(predictions).parent / "metrics.json"
            aggregation = json.loads(metadata.read_text()).get("score_aggregation") if metadata.is_file() else None
            return rank_metrics(top, labels, aggregation=aggregation)

    def prepare(self, root, env, python, archive=None, *, config=None):
        from .prepare import prepare_research
        return prepare_research(root, env, python, archive, config=config)


    def inspect(self, scenario):
        if scenario.task_manifest is None:
            raise ValueError("TIGER requires scenario.task_manifest; run openrse prepare-tiger first.")
        self.scenario = scenario
        self.manifest = load_manifest(scenario.task_manifest)
        if (scenario.metric, scenario.direction, scenario.seed) != ("ndcg_at_10", "max", 2024):
            raise ValueError("TIGER requires ndcg_at_10/max and seed=2024.")
        self.source_mode = scenario.source_mode == "source"
        self.mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
        if self.mode == "retrain" and not self.source_mode:
            raise ValueError("TIGER retraining requires source_mode=source.")
        if scenario.protocol_id != execution_protocol_id(protocol_id(self.manifest, self.mode), scenario.execution):
            raise ValueError("TIGER protocol differs from the prepared checkpoint protocol.")
        if input_fingerprint(Path(self.manifest["input"])) != self.manifest["data_sha256"]:
            raise ValueError("Prepared TIGER input data changed.")
        if self.mode=="fixed_checkpoint" and file_hash(Path(self.manifest["checkpoint"])) != self.manifest["checkpoint_sha256"]:
            raise ValueError("Prepared TIGER checkpoint changed.")
        if source_digest(scenario.repository) != self.manifest["source_sha256"]:
            raise ValueError("Prepared TIGER baseline source changed.")
        for relative in EDITABLE:
            if not (scenario.repository / relative).is_file():
                raise ValueError(f"Missing TIGER source: {relative}")
        if self.source_mode:
            self.validate_changes(scenario.repository, scenario.repository)
            return {"ready": True, "task": scenario.task_id, "description":
                    f"TIGER/Beauty {self.mode}; full public validation, beam=30"}
        return {"ready": True, "task": scenario.task_id,
                "description": "AutoRSE-derived TIGER/Beauty; full public validation, fixed 2-epoch checkpoint, beam=30"}

    def required_artifacts(self):
        files = ["checkpoint.pt", "protocol.json", "validation.npz", "metrics.json"]
        return files + ["truth.npz"] if getattr(self, "source_mode", False) else files

    def source_layout(self, scenario):
        mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
        if scenario.source_mode == "source":
            from openrse.tasks.autorse.source import RESERVED
            return {
                "source_mode": True,
                "editable_paths": list(scenario.editable_paths or ["."]),
                "protected_paths": ["train.py"] if mode == "fixed_checkpoint" else [],
                "reserved_directories": sorted(RESERVED),
            }
        return {
            "source_mode": False,
            "editable_paths": sorted(EDITABLE),
            "protected_paths": ["train.py"],
            "reserved_directories": [],
        }

    def editable_files(self, scenario, workspace=None, *, suffixes=None):
        from openrse.tasks.autorse.source import RESERVED, files as workspace_files
        root = Path(workspace if workspace is not None else scenario.repository).resolve()
        allowed_suffixes = set(suffixes) if suffixes is not None else set(SOURCE_SUFFIXES)
        if scenario.source_mode != "source":
            return {
                name: root / name
                for name in sorted(EDITABLE)
                if (root / name).is_file() and Path(name).suffix in allowed_suffixes
            }
        mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
        paths = scenario.editable_paths
        result = {}
        for name, path in sorted(workspace_files(root).items()):
            parts = Path(name).parts
            if any(part.startswith(".") or part in RESERVED for part in parts):
                continue
            if mode == "fixed_checkpoint" and name == "train.py":
                continue
            if paths and "." not in paths and not allowed(name, paths):
                continue
            if path.suffix not in allowed_suffixes:
                continue
            result[name] = path
        return result

    def validate_changes(self, parent, workspace):
        before, after = source_snapshot(parent), source_snapshot(workspace)
        if getattr(self, "source_mode", False):
            source_digest(workspace)  # Reject symbolic links before accepting a candidate.
            entries = {"evaluate.py"}
            if self.mode == "retrain":
                entries.add("train.py")
            if any(not (workspace / name).is_file() for name in entries):
                raise ValueError(f"TIGER needs candidate entry points: {sorted(entries)}")
            for key in before.keys() | after.keys():
                if before.get(key) == after.get(key):
                    continue
                name = Path(key).as_posix()
                if self.mode == "fixed_checkpoint" and name == "train.py":
                    raise ValueError("Fixed checkpoint decoding does not execute train.py.")
                paths = self.scenario.editable_paths
                if paths and "." not in paths and not allowed(name, paths):
                    raise ValueError(f"TIGER change outside task editable paths: {name}")
            return
        if before.keys() != after.keys():
            raise ValueError("TIGER decoding may not add or remove source files.")
        for relative in before:
            if before[relative] == after[relative]:
                continue
            name = EDITABLE.get(Path(relative).as_posix())
            if name is None:
                raise ValueError(f"TIGER decoding cannot modify {relative}")
            if protected_source((parent / relative).read_text(encoding="utf-8"), name) != protected_source(
                    (workspace / relative).read_text(encoding="utf-8"), name):
                raise ValueError(f"Only the body of {name} may change; preserve signature and surrounding source.")

    def checks_command(self, scenario, workspace):
        if getattr(self, "source_mode", False):
            script = ("import pathlib,sys; root=pathlib.Path(sys.argv[1]); "
                      "[compile(path.read_bytes(), str(path), 'exec') for path in root.rglob('*.py')]")
            return CommandSpec(argv=[scenario.python, "-I", "-B", "-c", script, str(workspace)],
                               cwd=workspace, timeout_seconds=60)
        return CommandSpec(argv=[scenario.python, "-m", "compileall", "-q", str(workspace)],
                           cwd=workspace, timeout_seconds=60)

    def _command(self, scenario, workspace, artifacts, stage, kind=None):
        worker = "source_protocol.py" if self.source_mode else "protocol.py"
        mode_args = ["--mode", self.mode, "--baseline", str(scenario.repository)] if self.source_mode else []
        if self.source_mode and kind is not None:
            mode_args.extend(["--kind", kind])
        flags = ["-I", "-B"] if self.source_mode else []
        return CommandSpec(argv=[scenario.python, *flags, str(Path(__file__).with_name(worker)), *mode_args,
            "--stage", stage, "--manifest", str(scenario.task_manifest), "--source", str(workspace),
            "--output", str(artifacts)], cwd=workspace, timeout_seconds=scenario.command_timeout)

    def training_command(self, scenario, plan, workspace, artifacts):
        command = self._command(scenario, workspace, artifacts, "stage", getattr(plan, "kind", "formal"))
        if self.source_mode and plan is not None:
            execution = resolve_execution(scenario, plan, workspace, artifacts)
            if self.mode == "fixed_checkpoint" and (execution["execution"].get("parameters") or execution["execution"].get("entrypoint")):
                raise ValueError("Fixed TIGER uses the declared evaluation entry; configure decoding in candidate source")
            try:
                self.validate_execution_parameters(scenario, execution["execution"].get("parameters", {}),
                    workspace=workspace, entrypoint=execution["execution"].get("entrypoint"))
            except (ValueError, OSError, SyntaxError) as exc:
                from openrse.execution.interfaces import CandidateFailure
                raise CandidateFailure({"message": "Execution parameter preflight failed before training", "reason": str(exc)}) from exc
            command.argv.extend(["--execution", str(artifacts / "execution.json")])
            command.timeout_seconds = execution["execution"].get("timeout_seconds", scenario.command_timeout)
        control = getattr(getattr(plan, "details", None), "parent_ranking_control", None)
        if self.supports_parent_ranking_control and control is not None and plan.kind == "formal":
            requirement = {**control.model_dump(mode="json", exclude_none=True), "experiment_id": plan.parent_id}
            command.argv.extend(["--parent-control-requirement", json.dumps(requirement, allow_nan=False)])
        return command

    def validation_command(self, scenario, workspace, artifacts):
        command = self._command(scenario, workspace, artifacts, "evaluate")
        if self.source_mode and (artifacts / "execution.json").is_file():
            command.argv.extend(["--execution", str(artifacts / "execution.json")])
        return command

    @property
    def supports_parent_ranking_control(self):
        return getattr(self, "source_mode", False) and self.mode == "fixed_checkpoint"

    def observation_capabilities(self, scenario):
        if scenario.source_mode != "source" or scenario.training_mode == "retrain":
            return {}
        common = {"phase": "before_evaluation", "executor": "task_preflight",
            "inputs": ["validation_histories", "candidate_checkpoint", "parent_predictions", "frozen_calibration"],
            "control": "parent_ranking_control"}
        return {
            "parent_ranking": {**common, "kind": "intent", "comparisons": ["invariance"],
                "description": "Neutral parameters reproduce the parent's ordered top-10 for user_count users."},
            "ranking_change": {**common, "kind": "mechanism", "comparisons": ["change"],
                "requires_change_threshold": True,
                "description": "Normal frozen calibration changes top-10 order for at least min_changed_users "
                    "of user_count users versus archived parent predictions, with the fixed beam contract."},
        }

    def verify_observation_receipts(self, request):
        from openrse.execution.interfaces import observation_capabilities, validate_observations
        validate_observations(request.plan.details, observation_capabilities(self, request.ctx.scenario),
                              require_binding=False)
        expected = {"parent_ranking": "parent_ranking", "ranking_change": "decoding"}
        observations = [o for o in request.plan.details.observations if o.capability in expected]
        if not observations:
            return
        receipt = json.loads((request.artifacts / "decoding_preflight.json").read_text(encoding="utf-8"))
        checks = {check["name"]: check for check in receipt["checks"]}
        for observation in observations:
            check = checks.get(expected[observation.capability], {})
            if not check.get("passed"):
                raise ValueError(f"Required task observation lacks a passing receipt: {observation.name}")
            if observation.capability == "ranking_change":
                minimum = request.plan.details.parent_ranking_control.min_changed_users
                if check.get("changed_users", -1) < minimum:
                    raise ValueError(f"Required ranking change was not measured: {observation.name}")

    def parent_control_validation_command(self, request):
        parent = request.ctx.champion
        if (not self.supports_parent_ranking_control or parent is None
                or request.plan.kind != "formal" or parent.experiment_id != request.plan.parent_id
                or parent.protocol_id != request.plan.protocol_id or not parent.checks_passed
                or parent.status != "success"):
            raise ValueError("Parent ranking control requires the measured parent under the same fixed protocol.")
        payload = {
            **request.plan.details.parent_ranking_control.model_dump(mode="json", exclude_none=True),
            "experiment_id": parent.experiment_id,
            "predictions": str(parent.artifacts.files["validation"].resolve()),
            "sha256": parent.artifacts.hashes["validation"],
        }
        command = self.validation_command(request.ctx.scenario, request.workspace, request.artifacts)
        command.argv.extend(["--parent-control", json.dumps(payload, allow_nan=False)])
        return command

    def read_evaluation(self, artifacts):
        report = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
        staged = json.loads((artifacts / "protocol.json").read_text(encoding="utf-8"))
        if getattr(self, "source_mode", False):
            import numpy as np
            from .source_protocol import rescore, validate_training_epochs
            expected = {"protocol_id": self.scenario.protocol_id, "training_mode": self.mode,
                        "data_sha256": self.manifest["data_sha256"], "checkpoint_sha256": file_hash(artifacts / "checkpoint.pt")}
            executor = getattr(self.scenario, "executor", "docker")
            if any(row.get("executor", "docker") != executor for row in (staged, report)):
                raise ValueError("TIGER executor differs from the configured task")
            if executor == "local" and (not isinstance(staged.get("local_runtime"), dict)
                    or not staged["local_runtime"] or staged["local_runtime"] != report.get("local_runtime")):
                raise ValueError("TIGER local runtime differs between training and inference")
            if any(staged.get(k) != v or report.get(k) != v for k, v in expected.items()):
                raise ValueError("TIGER source evaluation provenance differs from training or task.")
            if staged.get("kind") not in {"baseline","formal","probe"} or report.get("kind")!=staged["kind"]:
                raise ValueError("TIGER prediction and training purposes differ.")
            execution = read_request(artifacts / "execution.json") if (artifacts / "execution.json").is_file() else None
            limit = execution["execution"].get("max_evaluation_users") if execution else None
            if execution and (execution["protocol_id"] != self.scenario.protocol_id or execution["kind"] != staged["kind"]
                              or staged.get("execution_sha256") != execution["sha256"]
                              or report.get("execution_sha256") != execution["sha256"]):
                raise ValueError("TIGER execution receipt differs from the frozen request")
            if limit is not None and staged["kind"] != "probe":
                raise ValueError("Formal TIGER evaluation cannot use a probe subset")
            purpose = "probe" if execution and staged["kind"] == "probe" else "formal"
            if (not staged.get("candidate_source_sha256") or staged["candidate_source_sha256"] != report.get("candidate_source_sha256")
                    or report.get("purpose") != purpose or report.get("beam") != 30):
                raise ValueError("TIGER candidate source or formal protocol mismatch.")
            calibration = staged.get("calibration")
            path = artifacts / "calibration.json"
            if calibration is not None:
                if (self.mode != "fixed_checkpoint" or not path.is_file() or path.is_symlink()
                        or file_hash(path) != calibration["sha256"]
                        or report.get("calibration_sha256") != calibration["sha256"]):
                    raise ValueError("Frozen TIGER calibration differs from training or inference.")
            elif path.exists() or report.get("calibration_sha256") is not None:
                raise ValueError("Unexpected TIGER calibration without training evidence.")
            same = expected["checkpoint_sha256"] == self.manifest.get("checkpoint_sha256")
            if (self.mode == "fixed_checkpoint") != same:
                raise ValueError("TIGER checkpoint is incompatible with task training mode.")
            if self.mode == "retrain" and not (staged.get("optimizer", {}).get("parameter_update_observed") is True
                    and staged["optimizer"].get("steps", 0) > 0):
                raise ValueError("Missing TIGER retraining evidence.")
            if self.mode == "retrain":
                validate_training_epochs(staged.get("epochs", []), self.manifest["epochs"], execution)
            if execution and self.mode == "retrain":
                validate_execution_receipt(execution, staged["optimizer"].get("execution", {}))
            data = Path(self.manifest["input"])
            preflight_path = artifacts / "decoding_preflight.json"
            if ("decoding_preflight_version" in staged or "decoding_preflight_sha256" in report
                    or "decoding_preflight_version" in report or preflight_path.exists()):
                from . import preflight
                requirement = report.get("parent_control_requirement")
                if (self.mode != "fixed_checkpoint" or staged["kind"] != "formal"
                        or report.get("decoding_preflight_version") != preflight.VERSION
                        or "parent_control_requirement" not in report
                        or ("decoding_preflight_version" in staged and (
                            staged["decoding_preflight_version"] != preflight.VERSION
                            or "parent_control_requirement" not in staged or staged["parent_control_requirement"] != requirement))):
                    raise ValueError("TIGER decoding preflight report differs from the staged plan.")
                users = np.load(data / "validation/user_ids.npy", allow_pickle=False)
                digest = preflight.verify_receipt(artifacts, staged, requirement, report.get("parent_predictions_sha256"), users)
                if report.get("decoding_preflight_sha256") != digest:
                    raise ValueError("TIGER decoding preflight digest differs from the report.")
            if input_fingerprint(data) != expected["data_sha256"] or file_hash(artifacts / "validation.npz") != report["predictions_sha256"]:
                raise ValueError("TIGER independent scoring inputs changed.")
            truth = artifacts / "truth.npz"
            if file_hash(truth) != report.get("truth_sha256"):
                raise ValueError("TIGER validation truth archive changed.")
            with np.load(truth, allow_pickle=False) as archive:
                for key in ("user_ids", "target_items"):
                    if not np.array_equal(archive[key], np.load(data / "validation" / f"{key}.npy")[:limit]):
                        raise ValueError("TIGER archived truth differs from official validation.")
            metrics, short = rescore(data, artifacts / "validation.npz", aggregation=report.get("score_aggregation"), max_users=limit)
            claimed = report.get("metrics", {})
            if (not isinstance(claimed, dict) or any(type(v) not in (int, float) for v in claimed.values())
                    or metrics != claimed or short != report["diagnostics"].get("short_history_ndcg_at_10")):
                raise ValueError("Independent TIGER scores differ from report.")
            return metrics
        if staged != self.manifest:
            raise ValueError("TIGER staged protocol changed.")
        for key in ("protocol_id", "checkpoint_sha256", "data_sha256"):
            if report.get(key) != self.manifest[key]:
                raise ValueError(f"TIGER evaluation {key} mismatch.")
        if report.get("purpose") != "formal" or report.get("beam") != 30:
            raise ValueError("TIGER requires full formal validation with beam=30.")
        if file_hash(artifacts / "validation.npz") != report.get("predictions_sha256"):
            raise ValueError("TIGER predictions changed after evaluation.")
        if file_hash(artifacts / "checkpoint.pt") != self.manifest["checkpoint_sha256"]:
            raise ValueError("TIGER evaluation used a different checkpoint.")
        metrics = report["metrics"]
        if not metrics or any(type(v) not in (int, float) or not math.isfinite(v) for v in metrics.values()):
            raise ValueError("TIGER metrics must be finite numbers, never booleans.")
        return metrics

    def knowledge(self, scenario, champion):
        source = champion.artifacts.workspace if champion else scenario.repository
        facts = {"protocol": self.manifest["protocol_id"], "fixed_weights": True,
                 "training": {"epochs": 2, "seed": 2024, "batch_size": self.manifest.get("train_batch_size", 256)},
                 "inference_batch_size": self.manifest.get("inference_batch_size", 96), "beam": 30, "top_k": 10,
                 "editable_functions": EDITABLE, "source": {}}
        if getattr(self, "source_mode", False):
            facts.update(self.agent_context(scenario))
            facts.pop("editable_functions", None)
            facts["source"] = {Path(key).as_posix(): value for key, value in source_snapshot(source).items()}
        for relative, function in ({} if getattr(self, "source_mode", False) else EDITABLE).items():
            text = (source / relative).read_text(encoding="utf-8")
            node = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == function)
            facts["source"][relative] = {"line": node.lineno, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": "\n".join(text.splitlines()[node.lineno - 1:node.end_lineno])}
        if champion:
            path = champion.artifacts.files.get("metrics")
            if path:
                facts["measured_diagnostics"] = json.loads(path.read_text(encoding="utf-8"))["diagnostics"]
        return facts

    def analysis_diagnostics(self, artifacts):
        path = artifacts / "metrics.json"
        return {"values": json.loads(path.read_text(encoding="utf-8"))["diagnostics"],
                "artifact": str(path), "sha256": file_hash(path)}

    def segments(self, request):
        import numpy as np
        from openrse.contracts import ResearchFeedback
        from .protocol import rank_metrics
        data = Path(self.manifest["input"])
        users = np.load(data / "validation/user_ids.npy", allow_pickle=False)
        labels = np.load(data / "validation/target_items.npy", allow_pickle=False)
        train = data / "train_sequences"
        lookup = np.load(train / "user_ids.npy", allow_pickle=False)
        offsets = np.load(train / "offsets.npy", allow_pickle=False)
        rows = np.searchsorted(lookup, users)
        if np.any(rows >= len(lookup)) or not np.array_equal(lookup[rows], users):
            raise ValueError("Training history alignment failed")
        lengths = offsets[rows + 1] - offsets[rows]
        masks = {"short": lengths <= np.median(lengths), "long": lengths > np.median(lengths)}
        sources = [request.artifacts / "validation.npz"]
        parent = request.ctx.champion
        if parent and request.plan.kind != "baseline":
            sources.append(parent.artifacts.files["validation"])
        values = {}
        for index, path in enumerate(sources):
            aggregation = (json.loads((path.parent / "metrics.json").read_text()).get("score_aggregation")
                           if getattr(self, "source_mode", False) else None)
            if index and file_hash(path) != parent.artifacts.hashes["validation"]:
                raise ValueError("Parent predictions changed")
            with np.load(path, allow_pickle=False) as predictions:
                if not np.array_equal(predictions["user_ids"], users):
                    raise ValueError("Segment users differ from protocol")
                for name, mask in masks.items():
                    row = values.setdefault(name, {"users": int(mask.sum())})
                    if row["users"]:
                        score = rank_metrics(predictions["top_items"][mask], labels[mask],
                                             aggregation=aggregation)["ndcg_at_10"]
                        row["parent" if index else "current"] = score
                        if index:
                            row["delta"] = row["current"] - score
        return ResearchFeedback(kind="segments", summary="NDCG@10 by training history length.",
                                values=values, evidence=[str(path) for path in sources])

    def execution_capabilities(self, scenario):
        from openrse.tasks.autorse.execution_support import parameter_contract
        mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
        return {"parameters": parameter_contract("tiger", mode),
                "entrypoint": "A candidate-relative training script may be implemented when retraining; fixed-checkpoint mode keeps its evaluation entry."}

    def validate_execution_parameters(self, scenario, parameters, *, workspace=None, entrypoint=None):
        from openrse.tasks.autorse.execution_support import validate_parameters
        return validate_parameters(parameters, self.execution_capabilities(scenario)["parameters"], workspace, entrypoint)

    def resolve_execution_spec(self, scenario, kind, execution=None):
        from openrse.tasks.autorse.execution import resolve_execution_spec
        resolved = resolve_execution_spec(scenario, kind, execution)
        self.validate_execution_parameters(scenario, resolved.get("parameters", {}), entrypoint=resolved.get("entrypoint"))
        return resolved

    def agent_context(self, scenario):
        if getattr(self, "source_mode", False):
            from openrse.tasks.autorse.provenance import launcher_definition
            from openrse.tasks.autorse.data_context import data_context
            return {"protocol": scenario.protocol_id, "protocol_id": scenario.protocol_id, "fixed_weights": self.mode == "fixed_checkpoint",
                    **data_context("tiger", scenario, getattr(self, "manifest", {}), training_mode=self.mode),
                    "execution_capabilities": self.execution_capabilities(scenario),
                    "preset_role": "optional_hints_not_source_research_limits",
                    "instructions": "Examples and optional calibration are research hints, not a finite source action space. Implement the selected hypothesis in permitted source while preserving the declared training mode, execution limits and fixed scoring protocol.",
                    **({"training_launcher": launcher_definition(Path(__file__).with_name("source_protocol.py"), "run_trainer")}
                       if self.mode == "retrain" else {}),
                    "training_mode": self.mode, "editable_paths": scenario.editable_paths or ["."],
                    "protected": ["train.py"] if self.mode == "fixed_checkpoint" else [],
                    "training_entry": "train.py" if self.mode == "retrain" else None,
                    "prediction_entry": "evaluate.py:recommend", "beam": 30, "top_k": 10,
                    "generation_contract": "recommend must return ten distinct unseen catalog items per supplied history. "
                        "Across the entire call the tracked model.generate must emit exactly len(histories) * 30 beams "
                        "with num_beams=30. Extra calibration or pseudo-user generations count toward that total.",
                    **({"parent_ranking_control": {
                        "plan_field": "details.parent_ranking_control",
                        "schema": {"parameters": "nonempty object of neutral parameter overrides", "user_count": "positive integer"},
                        "effect": "For the first user_count validation users, keys in parameters override the frozen calibration "
                            "JSON (or an empty object). recommend reads TIGER_CALIBRATION_FILE and must reproduce the measured "
                            "parent's top-10 item IDs in order. Full evaluation uses the original frozen parameters.",
                    }, "optional_calibration": {
                        "entry": "calibrate.py:calibrate(input_dir: Path, checkpoint: Path, seed: int) -> dict",
                        "inputs": "Read-only fixed weights and training histories. input_dir/validation contains a "
                            "chronological inner holdout from training only. Formal validation rows and targets are withheld.",
                        "result": "Return a finite JSON object up to 1 MiB. The supervisor freezes calibration.json. "
                            "Read it in recommend using json.loads(Path(os.environ['TIGER_CALIBRATION_FILE']).read_text()). "
                            "With no calibrate.py the variable is absent during ordinary inference.",
                        "budget": "Runs inside the existing training job and its timeout. No separate research round.",
                    }} if self.mode == "fixed_checkpoint" else {}),
                    "formal_training": "The framework runs the candidate trainer for the pinned two epochs unless an explicit execution step/epoch limit bounds it, then reloads the saved checkpoint."
                    if self.mode == "retrain" else "The framework reuses the prepared checkpoint and loads candidate decoding code.",
                    "data_rules": "The candidate receives catalog features, training histories and an inner selection split for retraining. Formal labels are reserved for independent scoring."}
        return {"protocol_id": self.manifest["protocol_id"], "input_directory": self.manifest["input"],
                "checkpoint": self.manifest["checkpoint"], "fixed_weights": True,
                "formal_training": "Reuse the fixed checkpoint; never train from a coding subtask.",
                "data_rules": "Read metadata, semantic IDs, popularity and training histories if needed. "
                    "Never read validation targets or test labels from candidate code.",
                "inference_batch_size": self.manifest.get("inference_batch_size", 96),
                "editable_functions": EDITABLE}
