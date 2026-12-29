"""Stable self-evolution steps with method-independent output checks."""

import hashlib
import json

from openrse.contracts import DistilledExperience, EvidenceBundle, UpdateReceipt
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.methods import WorkflowStep
from dataclasses import replace
from openrse.runtime.workspace import file_digest


def update_input_sha256(request: UpdateInput) -> str:
    """Fingerprint the complete apply_update request to reject stale publications."""
    payload = {
        "ctx": request.ctx.model_dump(mode="json"),
        "result": request.result.model_dump(mode="json"),
        "evidence": request.evidence.model_dump(mode="json"),
        "experience": request.experience.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class SelectEvidenceStep(WorkflowStep[EvidenceInput, EvidenceBundle]):
    name = "select_evidence"
    input_type = EvidenceInput
    output_type = EvidenceBundle

    def validate_result(self, request: EvidenceInput, result: EvidenceBundle) -> None:
        if result.result != request.result:
            raise ValueError("Evidence selection must preserve the measured experiment result.")
        if result.result.round_id != request.ctx.round_id:
            raise ValueError("Selected evidence belongs to another round.")


class DistillExperienceStep(WorkflowStep[DistillInput, DistilledExperience]):
    name = "distill_experience"
    input_type = DistillInput
    output_type = DistilledExperience

    def validate_result(self, request: DistillInput, result: DistilledExperience) -> None:
        if not result.memories and not result.insights:
            raise ValueError("Experience distillation must produce memories or insights.")


class ApplyUpdateStep(WorkflowStep[UpdateInput, UpdateReceipt]):
    name = "apply_update"
    input_type = UpdateInput
    output_type = UpdateReceipt

    def __init__(self, services, registry):
        super().__init__(services, registry)

        def publish(request):
            result = request.result
            key = f"capability_publication:{result.experiment_id}"
            fingerprint = update_input_sha256(request)
            with services.store.stage_updates() as stage:
                method = registry.bind(self.spec, replace(services, store=stage), self.output_adapter.validate_python)
                receipt = method(request)
                self.validate_result(request, receipt)
                capabilities = stage.get("capabilities", {}) or {}
                hashes = {}
                for update in receipt.updates:
                    capabilities[update.target] = update.model_dump(mode="json")
                    for path in update.artifacts.values():
                        staged = services.store.resolve_artifact_path(path)
                        hashes[str(path)] = file_digest(staged)
                stage.set("capabilities", capabilities)
                stage.set(key, {"method": self.identity, "source": result.code_version,
                                "input_sha256": fingerprint, "hashes": hashes,
                                "output": receipt.model_dump(mode="json")})
            return receipt
        self.method = publish

    def checkpoint_input_sha256(self, request: UpdateInput) -> str:
        return update_input_sha256(request)

    def restore_checkpoint(self, request: UpdateInput, scope_id: str | None) -> None:
        # Publication can survive a crash immediately before the normal step receipt.
        store = self.services.store
        key = f"step:{scope_id or request.ctx.round_id}:{self.name}"
        saved = store.get(key)
        published = store.get(f"capability_publication:{request.result.experiment_id}")
        if published and published.get("input_sha256") == update_input_sha256(request):
            from pathlib import Path
            if (published.get("method") != self.identity or published.get("source") != request.result.code_version
                    or any(file_digest(Path(path)) != digest for path, digest in (published.get("hashes") or {}).items())):
                raise ValueError("Published capability version or artifact changed")
            if saved and saved["status"] == "running" and saved["method"] == self.identity:
                store.checkpoint(key, {
                    "status": "success", "method": self.identity,
                    "inputs_sha256": update_input_sha256(request),
                    "output": published["output"],
                }, request.ctx.round_id, self.name, {"recovered_publication": True})

    def validate_result(self, request: UpdateInput, result: UpdateReceipt) -> None:
        if result.after_version < request.ctx.memory_version:
            raise ValueError("Evolution cannot reduce the context-memory version.")
        if len(result.memory_ids) != len(set(result.memory_ids)):
            raise ValueError("An update receipt contains duplicate memory IDs.")
        if not result.memory_ids and not result.updates:
            raise ValueError("An update receipt must identify an updated capability or memory.")
        targets = [update.target for update in result.updates]
        if len(targets) != len(set(targets)):
            raise ValueError("An update receipt contains duplicate capability targets.")
        for update in result.updates:
            if not update.target.strip() or not update.version.strip():
                raise ValueError("Capability updates require a target and a version.")
            for path in update.artifacts.values():
                resolved = self.services.store.resolve_artifact_path(path)
                if not resolved.is_file():
                    raise ValueError(f"Capability update artifact does not exist: {path}")

