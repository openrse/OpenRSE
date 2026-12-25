"""Evolution distillation method implementations."""
from pydantic import model_validator
from pydantic_core import PydanticCustomError
from openrse.contracts import DistilledExperience, MemoryDraft, ResearchInsight
from openrse.evolution.interfaces import DistillInput
from openrse.methods import MethodServices
from openrse.methods import method_prompt
from openrse.evolution.methods.evidence import research_check_summary, result_reference
from openrse.runtime.llm import JsonReasoner


def _missing_reusable_method_fields(insight: ResearchInsight, *, source_mode: str) -> list[str]:
    """Return missing required field paths using existing truthiness semantics."""
    missing: list[str] = []
    if not insight.conditions:
        missing.append("conditions")
    if not insight.content.get("procedure"):
        missing.append("content.procedure")
    if source_mode == "source":
        for key in ("counterexample", "verification"):
            if not insight.content.get(key):
                missing.append(f"content.{key}")
    return missing


class _SourceReusableMethodInsight(ResearchInsight):
    """Local response wrapper that keeps ResearchInsight's exact JSON Schema."""

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return ResearchInsight.model_json_schema(*args, **kwargs)

    @model_validator(mode="after")
    def _check_source_reusable_fields(self):
        missing = _missing_reusable_method_fields(self, source_mode="source")
        if missing:
            raise PydanticCustomError(
                "reusable_method_contract",
                "Missing required reusable-method fields: {fields}. "
                "Return one complete JSON object grounded in the original evidence.",
                {"fields": ", ".join(missing)},
            )
        return self


class FactsOnlyDistiller:
    """Retain measurements without adding interpretations or recommendations."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: DistillInput) -> DistilledExperience:
        result = request.evidence.result
        return DistilledExperience(insights=[ResearchInsight(
            kind="experiment_facts",
            content={
                "experiment_id": result.experiment_id,
                "status": result.status,
                "checks_passed": result.checks_passed,
                "protocol_id": result.protocol_id,
                "metrics": dict(result.metrics),
                "check_summary": research_check_summary(result),
            },
            evidence=[result_reference(result)],
            conditions=f"Task {request.ctx.scenario.task_id}; protocol {result.protocol_id}.",
        )])


class ReflectiveSummaryDistiller:
    def __init__(self, services: MethodServices):
        self.reasoner = services.reasoner

    def __call__(self, request: DistillInput) -> DistilledExperience:
        draft = self.reasoner.complete(
            "distill_experience", {**request.evidence.model_dump(mode="json"),
                "check_summary": research_check_summary(request.evidence.result),
                **method_prompt("reflective_summary"), "goal": request.ctx.scenario.goal}, MemoryDraft
        )
        return DistilledExperience(memories=[draft])


class ReusableMethodsDistiller:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: DistillInput) -> DistilledExperience:
        source_mode = request.ctx.scenario.source_mode
        response_type = (
            _SourceReusableMethodInsight
            if source_mode == "source" and isinstance(self.services.reasoner, JsonReasoner)
            else ResearchInsight
        )
        insight = self.services.reasoner.complete("reusable_methods", {
            "evidence": request.evidence.model_dump(mode="json"),
            "check_summary": research_check_summary(request.evidence.result),
            "instruction":"Give an applicable procedure, counterexample and preconditions. "
                "Separate measurements from tentative recommendations. Include procedure, counterexample and "
                "verification in content; do not claim a method transfers without checking its conditions. "
                "Preserve overall observation status, even if the candidate subrecord passed. "
                "Never certify an old experiment by changing a frozen criterion (e.g. peak instead of first-step lr). "
                "A better criterion is a proposed new plan/check version; keep the old observation unresolved. "
                "Describe applicability and validation of that future version separately from measured facts.",
        }, response_type)
        if type(insight) is not ResearchInsight:
            insight = ResearchInsight.model_construct(**{f: getattr(insight, f) for f in ResearchInsight.model_fields})
        result = request.evidence.result
        missing = _missing_reusable_method_fields(insight, source_mode=source_mode)
        if "conditions" in missing or "content.procedure" in missing:
            raise ValueError("Reusable method needs conditions and a procedure")
        if missing:
            raise ValueError("Reusable source methods require a counterexample and observable verification")
        return DistilledExperience(insights=[insight.model_copy(update={"kind":"reusable_method",
            "evidence":[result_reference(result)]})])


def combine_experience(request: DistillInput, outputs: list[DistilledExperience]) -> DistilledExperience:
    return DistilledExperience(
        memories=[memory for output in outputs for memory in output.memories],
        insights=[insight for output in outputs for insight in output.insights],
    )
