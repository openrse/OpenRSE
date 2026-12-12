"""Hierarchical retrieval and shared portable memory contracts."""
import hashlib
import json
from pathlib import Path
from typing import Literal
from pydantic import Field
from openrse.contracts import Contract, KnowledgeBundle, KnowledgeSource, ResearchFeedback
from openrse.methods import MethodServices
from openrse.proposal.interfaces import KnowledgeInput
from openrse.proposal.methods.knowledge import TaskDiagnostics


class VirtualMLEConfig(Contract):
    backbone: str = Field(default="generic", min_length=1)
    context_tags: list[str] = Field(default_factory=lambda: ["recommendation"], min_length=1)
    short_window: int = Field(default=8, ge=1)
    long_memory_paths: list[Path] = Field(default_factory=list)


def memory_config(services, method):
    key = method if method in services.config.method_configs else "virtualmle"
    return services.method_config(key, VirtualMLEConfig)


def validate_memory_consumer(config, leaves):
    if "distill_experience.virtualmle_reflection" not in leaves or "apply_update.virtualmle_memory" not in leaves:
        raise ValueError("Typed trial reflections require a VirtualMLE reflection producer and memory consumer")
    if "apply_update.context_memory" in leaves:
        raise ValueError("context_memory cannot consume typed trial reflections; virtualmle_memory already "
                         "publishes ordinary context memories without a second context_memory updater")
    base = VirtualMLEConfig.model_validate(config.method_configs.get("virtualmle", {}))
    for name in ("distill_experience.virtualmle_reflection", "apply_update.virtualmle_memory"):
        effective = VirtualMLEConfig.model_validate(config.method_configs.get(name, base.model_dump()))
        if (effective.backbone, effective.context_tags) != (base.backbone, base.context_tags):
            raise ValueError("Reflection and memory publication must share provenance and applicability tags")



TRAJECTORY = "virtualmle:trajectory"


class CognitionRule(Contract):
    statement: str = Field(min_length=1)
    conditions: list[str] = Field(min_length=1)
    counterexample: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)


class CognitionSummary(Contract):
    format_version: Literal[1] = 1
    source_task: str
    source_protocol: str
    backbone: str
    rules: list[CognitionRule] = Field(default_factory=list)


class TrialReflection(Contract):
    interpretation: str = Field(min_length=1)
    next_action: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)



class HierarchicalMemory(TaskDiagnostics):
    def __init__(self, services: MethodServices):
        super().__init__(services)
        self.services = services

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        ctx, config = request.ctx, memory_config(self.services, "retrieve_knowledge.virtualmle_memory")
        bundle = super().__call__(request)
        rows = [row for row in self.services.store.get(TRAJECTORY, {}).values()
                if row["task_id"] == ctx.scenario.task_id and row["protocol_id"] == ctx.scenario.protocol_id][-config.short_window:]
        raw = json.dumps(rows, sort_keys=True, ensure_ascii=False)
        bundle.sources.append(KnowledgeSource(source="virtualmle:short_memory",
            sha256=hashlib.sha256(raw.encode()).hexdigest(), excerpt=raw,
            conditions="Current session trajectory; validation metrics retain their original protocol."))
        # Generic source excerpts are capped to the first eight and shortened.
        # Keep the semantic memory in structured diagnostics as well, ahead of
        # source-derived observations, so the generator actually receives it.
        memory = [ResearchFeedback(kind="virtualmle_short_memory",
            summary="Recent measured trials and their reflections in this task and protocol.",
            evidence=["virtualmle:short_memory"], values={"trials": rows})]
        for path in config.long_memory_paths:
            data = Path(path).read_bytes()
            summary = CognitionSummary.model_validate_json(data)
            if summary.format_version != 1:
                raise ValueError("Unsupported VirtualMLE cognition format")
            if summary.backbone != config.backbone:
                continue
            for index, rule in enumerate(summary.rules):
                if not set(rule.conditions).issubset(config.context_tags):
                    continue
                bundle.sources.append(KnowledgeSource(source=f"{path}#rule-{index}",
                    sha256=hashlib.sha256(data).hexdigest(),
                    excerpt=json.dumps({"source_task": summary.source_task,
                        "source_protocol": summary.source_protocol, "rule": rule.model_dump(),
                        "status": "transferred_hypothesis_requiring_target_validation"}, ensure_ascii=False),
                    conditions=", ".join(rule.conditions)))
                memory.append(ResearchFeedback(kind="virtualmle_long_memory",
                    summary="Applicable transferred heuristic requiring target validation.",
                    evidence=[f"{path}#rule-{index}"], values={
                        "source_task": summary.source_task, "source_protocol": summary.source_protocol,
                        "rule": rule.model_dump(), "source_sha256": hashlib.sha256(data).hexdigest(),
                        "status": "transferred_hypothesis_requiring_target_validation"}))
        bundle.diagnostics = [*memory, *bundle.diagnostics]
        return bundle
