import json
import re
from pathlib import Path

from openrse.contracts import CommandSpec
from openrse.tasks.base import InvalidProposalAction
from openrse.runtime.jobs import InterruptedJobError, _read_receipt
from openrse.runtime.workspace import SOURCE_PATTERNS, source_digest
from .provenance import REVISION, file_hash, input_fingerprint, launcher_definition
from .settings import InvalidSettingsAction, settings_patch, validate_settings
from .source import PROTECTED, check_changes
from .execution import execution_protocol_id


class PublicTaskAdapter:
    """Shared workspace and artifact checks for task-local workers and scorers."""

    default_device = "gpu:0"
    supports_source_research = True

    @property
    def observation_view_type(self):
        return self.task

    def segment_program(self):
        from .segment_groups import segment_program
        return segment_program(self.observation_view_type)

    @property
    def trusted_failure_codes(self):
        return self.source_mode

    def __init__(self):
        self.task = self.spec.TASK
        self.plan_keys = self.spec.PLAN_KEYS
        self.action_settings = self.spec.SETTINGS

    def prepare(self, root, env, python, archive=None, *, config=None):
        from .prepare import prepare_settings_task

        return prepare_settings_task(root, env, python, archive, self.spec, config=config)


    def inspect(self, scenario):
        if not scenario.task_manifest or not scenario.task_manifest.is_file():
            raise ValueError(
                f"Prepare {self.task} with openrse run {self.task}"
            )
        self.scenario = scenario
        self.manifest = json.loads(scenario.task_manifest.read_text(encoding="utf-8"))
        m = self.manifest
        if (m["task"], m["revision"], scenario.metric, scenario.seed, scenario.direction) != (
            self.task,
            REVISION,
            self.spec.METRIC,
            2024,
            "max",
        ):
            raise ValueError("Task identity, seed or metric mismatch")
        if (
            not Path(m["input"]).is_dir()
            or input_fingerprint(m["input"]) != m["data_sha256"]
            or source_digest(m["baseline"]) != m["source_sha256"]
            or m.get("protocol_id") != protocol_id(m)
            or scenario.protocol_id != execution_protocol_id(protocol_id(m), getattr(scenario, "execution", None))
        ):
            raise ValueError("Task inputs or evaluation protocol changed")
        if scenario.source_mode != m.get("source_mode", "legacy"):
            raise ValueError("Prepared source mode differs from the requested execution mode")
        if scenario.source_mode == "source" and (
            Path(m["prepared_source"]).resolve() != scenario.repository.resolve()
            or source_digest(scenario.repository) != m["prepared_sha256"]
        ):
            raise ValueError("Prepared algorithm repository differs from the frozen source")
        if self.config(scenario.repository) != {k: v[0] for k, v in self.spec.SETTINGS.items()}:
            raise ValueError("Baseline settings differ from upstream")
        return {"ready": True, "task": self.task}

    @property
    def source_mode(self):
        return getattr(getattr(self, "scenario", None), "source_mode", "legacy") == "source"

    def config(self, workspace):
        if not self.source_mode and {p.name for p in workspace.iterdir()} != {"model.json"}:
            raise ValueError("Only model.json is supported in this candidate workspace")
        raw = json.loads((workspace / "model.json").read_text())
        return validate_settings(self.task, self.spec.SETTINGS, raw, source=self.source_mode)

    def actions(self, ctx):
        return self.actions_for(ctx.champion.artifacts.workspace)

    def normalize_action(self, raw):
        try:
            return settings_patch(raw, self.spec.SETTINGS)
        except InvalidSettingsAction as exc:
            raise InvalidProposalAction(str(exc)) from exc

    def actions_for(self, workspace):
        current = self.config(workspace)
        return [
            {key: value}
            for key, values in self.spec.SETTINGS.items()
            for value in values
            if current[key] != value
        ]

    def validate_changes(self, parent, workspace):
        self.config(workspace)
        if self.source_mode:
            check_changes(self.task, parent, workspace, self.scenario.editable_paths)

    def source_layout(self, scenario):
        if scenario.source_mode == "source":
            from .source import RESERVED
            return {
                "source_mode": True,
                "editable_paths": list(scenario.editable_paths or SOURCE_PATTERNS),
                "protected_paths": list(PROTECTED[self.task]),
                "reserved_directories": sorted(RESERVED),
            }
        return {
            "source_mode": False,
            "editable_paths": ["model.json"],
            "protected_paths": [],
            "reserved_directories": [],
        }

    def editable_files(self, scenario, workspace=None, *, suffixes=None):
        root = Path(workspace if workspace is not None else scenario.repository).resolve()
        if scenario.source_mode != "source":
            target = root / "model.json"
            if target.is_file() and (suffixes is None or ".json" in set(suffixes)):
                return {"model.json": target}
            return {}
        from .source import editable_files
        return editable_files(self.task, root, scenario.editable_paths, suffixes=suffixes)

    def execution_capabilities(self, scenario):
        from .execution_support import parameter_contract
        return {"parameters": parameter_contract(self.task),
                "entrypoint": "A candidate-relative script may be chosen in the plan and implemented before training."}

    def validate_execution_parameters(self, scenario, parameters, *, workspace=None, entrypoint=None):
        from .execution_support import validate_parameters
        return validate_parameters(parameters, self.execution_capabilities(scenario)["parameters"], workspace, entrypoint)

    def resolve_execution_spec(self, scenario, kind, execution=None):
        from .execution import resolve_execution_spec
        resolved = resolve_execution_spec(scenario, kind, execution)
        self.validate_execution_parameters(scenario, resolved.get("parameters", {}), entrypoint=resolved.get("entrypoint"))
        return resolved

    def agent_context(self, scenario):
        if scenario.source_mode == "source":
            from .data_context import data_context
            return {"editable": list(scenario.editable_paths or SOURCE_PATTERNS),
                    "editable_paths": list(scenario.editable_paths or SOURCE_PATTERNS),
                    "protected": list(PROTECTED[self.task]), "training_mode": "retrain",
                    "training_launcher": launcher_definition(Path(self.spec.__file__).with_name("worker.py"), "train"),
                    "launcher_inputs": "The trusted launcher reads the candidate's model.json into cfg, then executes train(base, data, out, cfg, kind) with runtime.from_source() true. Candidate scripts receive the resulting CLI arguments.",
                    **{key: self.manifest[key] for key in ("training_entry", "inference_entry", "validation_samples", "dependencies")
                       if key in getattr(self, "manifest", {})},
                    **data_context(self.task, scenario, getattr(self, "manifest", {})),
                    "execution_capabilities": self.execution_capabilities(scenario),
                    "source_mode": "source", "configuration_hints": self.spec.SETTINGS,
                    "preset_role": "optional_hints_not_source_research_limits",
                    "instructions": "Inspect the repository and implement the research goal. The listed settings are optional search hints, not the source research action space. Source hypotheses may use other valid launcher values, add consumed configuration or implement new behavior in permitted source files. Respect task constraints, protected paths, execution limits and the fixed scoring protocol."}
        return {"editable": "model.json", "allowed_settings": self.spec.SETTINGS}

    def knowledge(self, scenario, champion):
        context = self.agent_context(scenario)
        launcher = context.get("training_launcher")
        if launcher:
            context["training_launcher"] = {key: value for key, value in launcher.items() if key != "source"}
        return {
            **context,
            "parent_settings": self.config(champion.artifacts.workspace),
            **({"configuration_examples": self.actions_for(champion.artifacts.workspace)}
               if self.source_mode else {"allowed_changes": self.actions_for(champion.artifacts.workspace)}),
        }

    def checks_command(self, scenario, workspace):
        self.config(workspace)
        if self.source_mode:
            check = "from pathlib import Path; [compile(p.read_bytes(), str(p), 'exec') for p in Path('.').rglob('*.py')]"
            return CommandSpec(argv=[scenario.python, "-I", "-c", check], cwd=workspace)
        return CommandSpec(argv=[scenario.python, "-m", "json.tool", "model.json"], cwd=workspace)

    def command(self, stage, workspace, artifacts, kind, execution=None):
        arguments = [stage, str(self.scenario.task_manifest), str(workspace), str(artifacts), kind]
        if execution is not None:
            arguments.append(str(artifacts / "execution.json"))
        python = self.scenario.python
        worker = Path(self.spec.__file__).with_name("worker.py")
        argv = [python, *(["-I"] if self.source_mode else []), str(worker), *arguments]
        job_dir = {"train": "training", "evaluate": "validation"}[stage]
        receipt_path = artifacts.parent / job_dir / "receipt.json"
        if receipt_path.exists():
            # Previously submitted jobs must retain their argv for LocalJobRunner's fingerprint.
            legacy_argv = [python, str(Path(__file__).with_name("worker.py")), *arguments]
            compatible = (argv,) if self.source_mode else (argv, legacy_argv)
            try:
                receipt = _read_receipt(receipt_path)
            except (OSError, ValueError) as exc:
                raise InterruptedJobError(
                    "Unreadable job receipt; reconcile the existing job"
                ) from exc
            if (
                not isinstance(receipt, dict)
                or receipt.get("cwd") != str(workspace.resolve())
                or receipt.get("argv") not in compatible
            ):
                raise InterruptedJobError("Output directory belongs to a different command")
            argv = receipt["argv"]
        timeout = (execution or {}).get("execution", {}).get("timeout_seconds", self.scenario.command_timeout)
        return CommandSpec(argv=argv, cwd=workspace, timeout_seconds=timeout)

    def training_command(self, scenario, plan, workspace, artifacts):
        self.config(workspace)
        if not self.source_mode:
            requested = (getattr(scenario, "execution", None), getattr(getattr(plan, "details", None), "execution", None))
            if any(value and value.model_dump(exclude_defaults=True, exclude_none=True) for value in requested):
                raise ValueError("Execution requests require source_mode=source")
            return self.command("train", workspace, artifacts, plan.kind)
        from .execution import resolve_execution
        execution = resolve_execution(scenario, plan, workspace, artifacts)
        if execution["execution"]["initialization"] != "fresh":
            raise ValueError(f"{self.task} requires fresh training initialization")
        if execution["execution"].get("training_user_limit") is not None and self.task != "hstu":
            raise ValueError(f"{self.task} does not expose a stable training-user subset; use a step budget")
        if execution["execution"].get("max_evaluation_users") is not None:
            raise ValueError(f"{self.task} keeps its evaluation population fixed; use a training-step probe budget")
        try:
            self.validate_execution_parameters(scenario, execution["execution"].get("parameters", {}),
                workspace=workspace, entrypoint=execution["execution"].get("entrypoint"))
        except (ValueError, OSError, SyntaxError) as exc:
            from openrse.execution.interfaces import CandidateFailure
            raise CandidateFailure({"message": "Execution parameter preflight failed before training", "reason": str(exc)}) from exc
        return self.command("train", workspace, artifacts, plan.kind, execution)

    def validation_command(self, scenario, workspace, artifacts):
        receipt = json.loads((artifacts / "training.json").read_text())
        from .execution import read_request
        execution = read_request(artifacts / "execution.json") if (artifacts / "execution.json").exists() else None
        return self.command("evaluate", workspace, artifacts, receipt["kind"], execution)

    def required_artifacts(self):
        files = ["checkpoint.pt", "validation.npz", "truth.npz", "protocol.json", "training.json"]
        if self.source_mode and self.task == "wukong":
            files.extend(f"preprocessing/{name}" for name in (
                "feature_processor.pkl", "feature_map.json", "inference_features.json", "inference_model.json"))
        return files

    def read_evaluation(self, artifacts):
        receipt = json.loads((artifacts / "protocol.json").read_text())
        training = json.loads((artifacts / "training.json").read_text())
        if (artifacts / "execution.json").is_file():
            from .execution import read_request, validate_execution_receipt
            validate_execution_receipt(read_request(artifacts / "execution.json"), training.get("execution", {}))
        if receipt.get("kind") != training["kind"]:
            raise ValueError("Prediction and training purposes differ")
        if (
            receipt["protocol"] != self.scenario.protocol_id
            or receipt["predictions"] != file_hash(artifacts / "validation.npz")
            or receipt["checkpoint"] != file_hash(artifacts / "checkpoint.pt")
        ):
            raise ValueError("Validation identity or artifact hash mismatch")
        if self.source_mode:
            from .worker import supplementary_hashes
            version = self.scenario.protocol_id.split("/", 1)[0]
            if version in ("autorse-isolated-v3", "autorse-isolated-v4"):
                if self.scenario.executor == "local":
                    runtime = training.get("local_runtime")
                    same_runtime = (isinstance(runtime, dict) and bool(runtime.get("python"))
                                    and Path(runtime["python"]) == Path(self.scenario.python)
                                    and receipt.get("local_runtime") == runtime
                                    and all(r.get("executor") == "local" and "image_id" not in r
                                            for r in (training, receipt)))
                else:
                    image = training.get("image_id", "")
                    same_runtime = (bool(re.fullmatch(r"sha256:[0-9a-f]{64}", image))
                                    and receipt.get("image_id") == image
                                    and all(r.get("executor", "docker") == "docker" and "local_runtime" not in r
                                            for r in (training, receipt)))
                if (not same_runtime or training.get("source_protocol") != version or receipt.get("source_protocol") != version
                        or not all(re.fullmatch(r"[0-9a-f]{64}", record.get("view_sha256", "")) for record in (training, receipt))):
                    raise ValueError("Missing or inconsistent source runtime and data view provenance")
                if version == "autorse-isolated-v4" or "sampling" in training:
                    from .sampling import validate_training_order
                    validate_training_order(training, self.task, version, training["view_sha256"], training.get("trained_source_sha256"))
            if (training.get("supplementary_hashes", {}) != supplementary_hashes(artifacts)
                    or training.get("supplementary_hashes", {}) != receipt.get("supplementary_hashes", {})):
                raise ValueError("Supplementary artifacts differ from training or inference")
            if (not training.get("trained_source_sha256")
                    or training["trained_source_sha256"] != receipt.get("inference_source_sha256")
                    or training["checkpoint"] != receipt["checkpoint"]):
                raise ValueError("Trained and evaluated candidate or checkpoint differ")
        # Truth is exported separately from inference by the trusted worker using the task Python.
        if receipt["truth"] != file_hash(artifacts / "truth.npz"):
            raise ValueError("Validation labels or sample identity changed")
        return self.score(artifacts / "validation.npz", artifacts / "truth.npz")


def protocol_id(m):
    prefix = m.get("source_protocol", "autorse-public-v2")
    return f"{prefix}/{m['task']}/seed2024/{m['data_sha256']}/{m['source_sha256']}"
