"""Evolution distillation method implementations."""
import json

from pydantic import Field

from openrse.contracts import (
    Contract, DistilledExperience, ExperimentPlan, ExperimentResult, MemoryDraft, ResearchInsight,
)
from openrse.evolution.interfaces import DistillInput
from openrse.methods import MethodServices
from openrse.methods import method_prompt
from openrse.evolution.methods.evidence import research_check_summary, result_reference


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


class MechanismFollowUp(Contract):
    interpretation: str = Field(pattern=r"\S")
    next_question: str = Field(pattern=r"\S")
    suggested_change: str = Field(pattern=r"\S")
    expected_observation: str = Field(pattern=r"\S")


class MechanismFeedbackDistiller:
    """Carry a tested mechanism and its reference design into the next round."""

    def __init__(self, services: MethodServices):
        self.store = services.store
        self.reasoner = services.reasoner

    def __call__(self, request: DistillInput) -> DistilledExperience:
        result = request.evidence.result
        ctx = request.ctx
        plan = ExperimentPlan.model_validate(self.store.get(f"execution_plan:{result.experiment_id}"))
        if (plan.experiment_id, plan.round_id, plan.protocol_id) != (
            result.experiment_id, result.round_id, result.protocol_id
        ):
            raise ValueError("Mechanism feedback requires the experiment's recorded plan.")

        reference = ctx.champion
        if reference is None or reference.experiment_id != plan.parent_id:
            raw_reference = self.store.get(f"result:{plan.parent_id}") if plan.parent_id else None
            reference = ExperimentResult.model_validate(raw_reference) if raw_reference else None

        metric = ctx.scenario.metric
        comparable_reference = (
            reference is not None and reference.status == "success" and reference.protocol_id == result.protocol_id
        )
        reference_score = reference.metrics.get(metric) if comparable_reference else None
        score = result.metrics.get(metric) if result.status == "success" else None
        metric_delta = score - reference_score if score is not None and reference_score is not None else None
        current_best = self.store.get("champion")
        next_reference = current_best["experiment_id"] if current_best else plan.parent_id
        proposal = plan.proposal
        attempt = result.attempts[-1].evidence if result.attempts else {}
        changed_files = attempt.get("source_changes")
        record = {
            "experiment_id": result.experiment_id,
            "reference_experiment_id": plan.parent_id,
            "reference_code_version": result.parent_code_version,
            "candidate_code_version": result.evaluated_code_version or result.code_version,
            "hypothesis": proposal.hypothesis,
            "change_object": proposal.change_object,
            "expected_impact": proposal.expected_impact,
            "verification": proposal.verification,
            "planned_change": plan.details.implementation_task,
            "observed_changed_files": sorted(changed_files) if changed_files is not None else None,
            "protocol_id": result.protocol_id,
            "metric": metric,
            "direction": ctx.scenario.direction,
            "reference_score": reference_score,
            "candidate_score": score,
            "metric_delta": metric_delta,
            "execution_status": result.status,
            "disposition": result.disposition,
            "stage": result.stage,
            "error": result.error,
            "analysis_summary": result.analysis.summary if result.analysis else None,
            "check_summary": research_check_summary(result),
        }
        from openrse.proposal.methods.research_line import selected_mechanism
        candidate = selected_mechanism(self.store, plan)
        if candidate:
            record["research_role"] = candidate.role
            record["mechanism_program"] = candidate.hypothesis.program.model_dump(mode="json")
            record["catalog_source_sha256"] = candidate.catalog_source_sha256
        if result.status == "failed" and not result.artifacts.workspace.is_dir():
            # Qualification can end before there is candidate source for the reasoning harness.
            follow_up = MechanismFollowUp(
                interpretation="The experiment ended without a measured outcome for the hypothesis.",
                next_question="Can the planned change pass the stage that prevented evaluation?",
                suggested_change="Resolve the recorded blocker and repeat the planned change on the reference design.",
                expected_observation=proposal.verification.strip() or "The previously blocked stage completes.",
            )
        else:
            follow_up = self.reasoner.complete("distill_experience", {
                "mechanism_record": record,
                "next_reference_experiment_id": next_reference,
                "instructions": (
                    "Interpret the outcome in the context of the tested change and its reference. "
                    "Keep measured facts separate from explanations, and keep unmeasured outcomes unresolved. "
                    "Give one open question, a concrete follow-up change on the supplied next reference, "
                    "and an observable result that would discriminate explanations. "
                    "Use the tested experiment as evidence even when it underperformed. "
                    "Preserve other mechanisms of the next reference in the suggested test."
                ),
            }, MechanismFollowUp)
        recommendation = {
            "reference_experiment_id": next_reference,
            "evidence_experiment_id": result.experiment_id,
            "next_question": follow_up.next_question,
            "suggested_change": follow_up.suggested_change,
            "expected_observation": follow_up.expected_observation,
        }
        return DistilledExperience(memories=[MemoryDraft(
            fact=json.dumps(record, ensure_ascii=False, sort_keys=True),
            interpretation=follow_up.interpretation,
            recommendation=json.dumps(recommendation, ensure_ascii=False, sort_keys=True),
            conditions=f"Task {ctx.scenario.task_id}; protocol {result.protocol_id}.",
        )])


class ReusableMethodsDistiller:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: DistillInput) -> DistilledExperience:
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
        }, ResearchInsight)
        result = request.evidence.result
        if not insight.conditions or not insight.content.get("procedure"):
            raise ValueError("Reusable method needs conditions and a procedure")
        if request.ctx.scenario.source_mode == "source" and not all(
            insight.content.get(key) for key in ("counterexample", "verification")
        ):
            raise ValueError("Reusable source methods require a counterexample and observable verification")
        return DistilledExperience(insights=[insight.model_copy(update={"kind":"reusable_method",
            "evidence":[result_reference(result)]})])


def combine_experience(request: DistillInput, outputs: list[DistilledExperience]) -> DistilledExperience:
    return DistilledExperience(
        memories=[memory for output in outputs for memory in output.memories],
        insights=[insight for output in outputs for insight in output.insights],
    )
