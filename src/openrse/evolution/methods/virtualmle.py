"""Evidence-grounded reflection, cognition distillation and idempotent publication."""
from dataclasses import replace
from pathlib import Path
from typing import Literal
from pydantic import Field, create_model
from openrse.contracts import CapabilityUpdate, DistilledExperience, ResearchInsight, UpdateReceipt
from openrse.evolution.interfaces import DistillInput, UpdateInput
from openrse.evolution.methods.updates import ContextMemoryUpdater, combine_updates
from openrse.methods import MethodServices
from openrse.proposal.methods.virtualmle import (
    TRAJECTORY, CognitionRule, CognitionSummary, TrialReflection, memory_config,
)
from openrse.workflow import write_json



def source_record(store, ctx, result):
    plan = store.get(f"execution_plan:{result.experiment_id}")
    if not plan or plan["protocol_id"] != result.protocol_id or plan["round_id"] != ctx.round_id:
        raise ValueError("VirtualMLE memory requires an attributed frozen plan")
    return {"experiment_id": result.experiment_id, "task_id": ctx.scenario.task_id,
        "protocol_id": result.protocol_id, "hypothesis": plan["proposal"]["hypothesis"],
        "change_object": plan["proposal"]["change_object"],
        "action": plan["proposal"]["action"], "execution": plan["details"]["execution"],
        "status": result.status, "checks_passed": result.checks_passed,
        "validation_metrics": dict(result.metrics), "error": result.error,
        "evidence": [f"execution_plan:{result.experiment_id}", f"result:{result.experiment_id}"]}


def reflection_response(evidence):
    return create_model("GroundedTrialReflection", __base__=TrialReflection,
        evidence=(list[Literal[tuple(sorted(evidence))]], Field(min_length=1)))


def cognition_response(task, protocol, backbone, tags, evidence):
    """Bind provenance, applicability and evidence before any memory is published."""
    fields = {}
    if tags:
        rule = create_model("GroundedCognitionRule", __base__=CognitionRule,
            conditions=(list[Literal[tuple(tags)]], Field(min_length=1,
                description="Choose supplied context tags exactly; put additional caveats in the statement.")),
            evidence=(list[Literal[tuple(sorted(evidence))]], Field(min_length=1,
                description="Choose supplied evidence IDs exactly, without adding explanatory text.")))
        fields["rules"] = (list[rule], Field(default_factory=list))
    else:
        fields["rules"] = (list[CognitionRule], Field(default_factory=list, max_length=0))
    return create_model("GroundedCognitionSummary", __base__=CognitionSummary,
        source_task=(Literal[task], task), source_protocol=(Literal[protocol], protocol),
        backbone=(Literal[backbone], backbone), **fields)


class ReflectionDistiller:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: DistillInput) -> DistilledExperience:
        ctx, result = request.ctx, request.evidence.result
        store, config = self.services.store, memory_config(self.services, "distill_experience.virtualmle_reflection")
        record = source_record(store, ctx, result)
        history = list(store.get(TRAJECTORY, {}).values())
        allowed = set(record["evidence"])
        reflection = self.services.reasoner.complete("virtualmle_reflection", {
            "trial": record, "previous_trials": history[-config.short_window:],
            "evidence": request.evidence.model_dump(mode="json"),
            "instruction": "Reflect on the observed change, result and plausible mechanism. Distinguish "
                "measurements from causal hypotheses; record limitations, failed directions and a next action. "
                "Use only the supplied current trial evidence IDs. Never use test metrics."}, reflection_response(allowed))
        if not set(reflection.evidence).issubset(allowed):
            raise ValueError("Reflection cites evidence outside its measured trial")
        record["reflection"] = reflection.model_dump(mode="json")
        insights = [ResearchInsight(kind="virtualmle_trial", content=record,
                    evidence=record["evidence"], conditions=f"Task {ctx.scenario.task_id}; {result.protocol_id}")]
        if int(ctx.round_id) == self.services.config.budget.max_rounds:
            trajectory = [*history, record]
            allowed = {ref for row in trajectory for ref in row["evidence"]}
            summary = self.services.reasoner.complete("virtualmle_cognition", {
                "trajectory": trajectory, "source_task": ctx.scenario.task_id,
                "source_protocol": ctx.scenario.protocol_id, "backbone": config.backbone,
                "context_tags": config.context_tags,
                "instruction": "Distill the completed session into conditional tuning heuristics. "
                    "Every rule needs evidence from this trajectory, an applicability tag subset of context_tags, "
                    "and a counterexample or limitation. These are tentative priors requiring validation on a new "
                    "dataset. Do not transfer numeric validation scores as target-task results. Return no rules "
                    "if the session contains insufficient evidence. Preserve source_task, source_protocol and backbone."},
                cognition_response(ctx.scenario.task_id, ctx.scenario.protocol_id, config.backbone,
                    config.context_tags, allowed))
            if (summary.source_task, summary.source_protocol, summary.backbone) != (
                    ctx.scenario.task_id, ctx.scenario.protocol_id, config.backbone):
                raise ValueError("Cognition summary changed its source provenance")
            for rule in summary.rules:
                if not set(rule.evidence).issubset(allowed) or not set(rule.conditions).issubset(config.context_tags):
                    raise ValueError("Cognition rule has unsupported evidence or applicability")
            insights.append(ResearchInsight(kind="virtualmle_cognition", content=summary.model_dump(mode="json"),
                evidence=sorted(allowed), conditions="Conditional prior; validate again on the target dataset."))
        return DistilledExperience(insights=insights)


class MemoryUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        store, ctx, result = self.services.store, request.ctx, request.result
        key = f"virtualmle:receipt:{result.experiment_id}"
        if store.get(key):
            return UpdateReceipt.model_validate(store.get(key))
        trials = [i for i in request.experience.insights if i.kind == "virtualmle_trial"]
        summaries = [i for i in request.experience.insights if i.kind == "virtualmle_cognition"]
        context = request.experience.model_copy(update={"insights": [i for i in request.experience.insights
            if i.kind not in {"virtualmle_trial", "virtualmle_cognition"}]})
        if len(trials) != 1 or len(summaries) > 1:
            raise ValueError("VirtualMLE update requires one trial reflection and at most one summary")
        record = trials[0].content
        original = source_record(store, ctx, result)
        if {key: record.get(key) for key in original} != original:
            raise ValueError("Reflection altered the measured trial record")
        TrialReflection.model_validate(record["reflection"])
        rows = store.get(TRAJECTORY, {})
        if result.experiment_id in rows and rows[result.experiment_id] != record:
            raise ValueError("VirtualMLE trial memory changed on replay")
        rows[result.experiment_id] = record
        directory = ctx.run_dir / "policies" / result.experiment_id / "virtualmle"
        short_path = directory / "short_memory.json"
        files = {"short_memory": short_path}
        summary = None
        if summaries:
            summary = CognitionSummary.model_validate(summaries[0].content)
            config = memory_config(self.services, "apply_update.virtualmle_memory")
            allowed = {reference for row in rows.values() for reference in row["evidence"]}
            if (summary.source_task, summary.source_protocol, summary.backbone) != (
                    ctx.scenario.task_id, ctx.scenario.protocol_id, config.backbone):
                raise ValueError("Long memory must preserve its source task, protocol and backbone")
            if any(not set(rule.evidence).issubset(allowed) or
                   not set(rule.conditions).issubset(config.context_tags) for rule in summary.rules):
                raise ValueError("Long memory has unsupported evidence or applicability")
            path = directory / "cognition.json"
            files["long_memory"] = path
        # Preserve other distillers' facts and ordinary memories through the existing
        # consumer. ApplyUpdateStep stages both consumers in one publication.
        context_receipt = None
        if context.memories or context.insights:
            context_receipt = ContextMemoryUpdater(self.services)(replace(request, experience=context))
        write_json(short_path, list(rows.values()))
        if summary is not None:
            write_json(files["long_memory"], summary)
        store.set(TRAJECTORY, rows)
        receipt = UpdateReceipt(after_version=ctx.memory_version, updates=[CapabilityUpdate(
            target="virtualmle_memory", version=result.experiment_id, artifacts=files)])
        if context_receipt is not None:
            receipt = combine_updates(request, [context_receipt, receipt])
        store.set(key, receipt.model_dump(mode="json"))
        return receipt
