"""EvoRec skill distillation from the framework's recorded experiment trajectories."""

from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
import re
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from openrse.contracts import (
    AppConfig, Contract, DistilledExperience, ExperimentResult, ResearchContext, ResearchInsight,
    TrialObservation, UpdateReceipt,
)
from openrse.evolution.interfaces import DistillInput, UpdateInput
from openrse.evolution.methods.distillation import FactsOnlyDistiller
from openrse.evolution.methods.updates import ContextMemoryUpdater, combine_updates, publish
from openrse.methods import MethodServices
from openrse.orchestrator import GreedySearchPolicy
from openrse.store import RunStore


DISTILL_CONFIG = "distill_experience.evorec_periodic_skills"
UPDATE_CONFIG = "apply_update.evorec_skill_library"
SKILL_LIBRARY = "evorec_skills"
SKILL_PATCH = "evorec_skill_patch"
VERDICT_WEIGHTS = {"success": 0.5, "fail": 0.3, "neutral": 0.2}


class EvoRecDistillConfig(Contract):
    interval: int = Field(default=5, ge=1, le=50)
    sample_size: int = Field(default=4, ge=1, le=20)


class EvoRecLibraryConfig(Contract):
    similarity_threshold: float = Field(default=0.6, gt=0, le=1)
    max_skills: int = Field(default=20, ge=1, le=32)


class Skill(Contract):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]
    scope: Literal["research", "engineering", "diagnosis"]
    applies_to: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
    procedure: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
    evidence: list[str] = Field(min_length=1, max_length=20)


class SkillBatch(Contract):
    skills: list[Skill] = Field(max_length=4)


class PublishedSkill(Skill):
    skill_id: str
    revision: int = Field(ge=1)


class SkillLibrary(Contract):
    format_version: Literal[1] = 1
    task_id: str
    protocol_id: str
    skills: list[PublishedSkill]
    operations: list[dict] = Field(default_factory=list)


def load_library(ctx: ResearchContext) -> list[PublishedSkill]:
    capability = ctx.capabilities.get(SKILL_LIBRARY)
    if capability is None:
        return []
    library = SkillLibrary.model_validate_json(capability.artifacts["report"].read_bytes())
    if library.task_id != ctx.scenario.task_id or library.protocol_id != ctx.scenario.protocol_id:
        raise ValueError("The skill library belongs to a different task or protocol")
    return library.skills


def recent_trajectories(store: RunStore, ctx: ResearchContext, through: int, window: int) -> list[dict]:
    """Read a bounded window of attributed results, including failed experiments."""
    trajectories = []
    for number in range(through, max(0, through - window), -1):
        round_id = f"{number:03d}"
        key = f"round:{round_id}:observation"
        entry = store.get(key)
        if entry is None:
            continue
        observation = TrialObservation.model_validate(entry)
        raw = store.get(f"result:{observation.experiment_id}")
        if raw is None or observation.protocol_id != ctx.scenario.protocol_id:
            continue
        result = ExperimentResult.model_validate(raw)
        if (result.experiment_id != observation.experiment_id or result.protocol_id != observation.protocol_id
                or result.round_id != round_id or observation.round_id != round_id):
            raise ValueError("Trajectory result does not match its recorded round and protocol")
        gain = observation.metric_delta
        if gain is not None and ctx.scenario.direction == "min":
            gain = -gain
        verdict = "neutral"
        if result.status != "success" or not result.checks_passed or (gain is not None and gain < 0):
            verdict = "fail"
        elif gain is not None and gain > 0:
            verdict = "success"
        attempt = result.attempts[-1].evidence if result.attempts else {}
        diagnostic = observation.diagnostic.get("excerpt") or observation.error or ""
        trajectories.append({
            "experiment_id": result.experiment_id, "round_id": result.round_id,
            "hypothesis": observation.hypothesis[:800], "change_object": observation.change_object[:240],
            "stage": result.stage, "status": result.status, "verdict": verdict,
            "metric_delta": observation.metric_delta, "metrics": result.metrics,
            "parent_code_version": result.parent_code_version, "code_version": result.code_version,
            "source_changes": dict(list(attempt.get("source_changes", {}).items())[:12]),
            "training_log": attempt.get("training", {}).get("log"),
            "diagnostic": str(diagnostic)[:800],
            "analysis_summary": result.analysis.summary[:800] if result.analysis else None,
            "references": [key, *observation.evidence],
        })
    return trajectories


def balanced_batch(trajectories: list[dict], size: int) -> list[dict]:
    buckets = {verdict: deque(row for row in trajectories if row["verdict"] == verdict)
               for verdict in VERDICT_WEIGHTS}
    counts = dict.fromkeys(buckets, 0)
    batch = []
    for _ in range(min(size, len(trajectories))):
        # Represent each available verdict before allocating the remaining slots
        # by its target weight. Empty buckets release their slots to other verdicts.
        verdict = min((key for key, rows in buckets.items() if rows),
                      key=lambda key: counts[key] / VERDICT_WEIGHTS[key])
        batch.append(buckets[verdict].popleft())
        counts[verdict] += 1
    return batch


class EvoRecPeriodicSkills(FactsOnlyDistiller):
    def __init__(self, services: MethodServices):
        self.services = services
        self.settings = services.method_config(DISTILL_CONFIG, EvoRecDistillConfig)

    def __call__(self, request: DistillInput) -> DistilledExperience:
        experience = super().__call__(request)
        ctx = request.ctx
        number = int(ctx.round_id)
        if number < 1 or number % self.settings.interval:
            return experience
        records = recent_trajectories(self.services.store, ctx, number, self.settings.interval)
        batch = balanced_batch(records, self.settings.sample_size)
        if not batch:
            return experience
        response = SkillBatch.model_validate(self.services.reasoner.complete("evorec_distill_skills", {
            "objective": ctx.scenario.goal,
            "trajectories": batch,
            "active_skills": [skill.model_dump(mode="json") for skill in load_library(ctx)],
            "instruction": (
                "Extract reusable procedures for research, engineering or diagnosis from the supplied "
                "trajectories. Describe when each applies, how to perform it and what to verify. "
                "Cite the exact experiment_id values in evidence. Mark tentative lessons as conditional "
                "and preserve failed and neutral evidence. Return an empty list when the evidence "
                "does not support a reusable procedure. A refined skill should include any still-valid "
                "steps from its previous version."
            ),
        }, SkillBatch))
        references = {row["experiment_id"]: row["references"] for row in batch}
        insights = list(experience.insights)
        for skill in response.skills:
            if not set(skill.evidence).issubset(references):
                raise ValueError("Skill evidence must cite experiment IDs from the distillation batch")
            insights.append(ResearchInsight(kind=SKILL_PATCH, content=skill.model_dump(mode="json"),
                conditions=skill.applies_to,
                evidence=list(dict.fromkeys(ref for key in skill.evidence for ref in references[key]))))
        return experience.model_copy(update={"insights": insights})


def skill_words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def similar_skill(skill: Skill, candidates: Sequence[Skill], threshold: float) -> int | None:
    terms = skill_words(f"{skill.name} {skill.applies_to}")
    best, similarity = None, 0.0
    for index, candidate in enumerate(candidates):
        if candidate.scope != skill.scope:
            continue
        other = skill_words(f"{candidate.name} {candidate.applies_to}")
        score = len(terms & other) / max(1, len(terms | other))
        if score >= threshold and score > similarity:
            best, similarity = index, score
    return best


def combined_evidence(first: Skill, second: Skill) -> list[str]:
    return list(dict.fromkeys([*first.evidence, *second.evidence]))[:20]


class EvoRecSkillLibrary(ContextMemoryUpdater):
    """Publish versioned skills and retain ordinary fact and reflection memories."""

    def __init__(self, services: MethodServices):
        super().__init__(services)
        self.settings = services.method_config(UPDATE_CONFIG, EvoRecLibraryConfig)

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        patches = [Skill.model_validate(insight.content) for insight in request.experience.insights
                   if insight.kind == SKILL_PATCH]
        ordinary = request.experience.model_copy(update={
            "insights": [insight for insight in request.experience.insights if insight.kind != SKILL_PATCH],
        })
        receipts = []
        if ordinary.insights or ordinary.memories:
            receipts.append(super().__call__(replace(request, experience=ordinary)))
        if patches:
            receipts.append(self._update(request, patches))
        return combine_updates(request, receipts)

    def _update(self, request: UpdateInput, patches: list[Skill]) -> UpdateReceipt:
        candidates = []
        operations = []
        threshold = self.settings.similarity_threshold
        for patch in patches:
            index = similar_skill(patch, candidates, threshold)
            if index is None:
                candidates.append(patch)
                continue
            prior = candidates[index]
            procedure = "\n".join(dict.fromkeys([prior.procedure, patch.procedure]))
            candidates[index] = prior.model_copy(update={
                "procedure": procedure if len(procedure) <= 1200 else prior.procedure,
                "evidence": combined_evidence(patch, prior),
            })
            operations.append({"operation": "merge", "skill_name": prior.name, "evidence": patch.evidence})

        library = load_library(request.ctx)
        for candidate in candidates:
            index = similar_skill(candidate, library, threshold)
            if index is None:
                key = f"{candidate.scope}\n{candidate.name.casefold()}\n{candidate.applies_to.casefold()}"
                skill_id = "skill-" + sha256(key.encode()).hexdigest()[:16]
                revision, operation = 1, "create"
            else:
                previous = library.pop(index)
                skill_id = previous.skill_id
                revision, operation = previous.revision + 1, "refine"
                candidate = candidate.model_copy(update={"evidence": combined_evidence(candidate, previous)})
            library.append(PublishedSkill(**candidate.model_dump(), skill_id=skill_id, revision=revision))
            operations.append({"operation": operation, "skill_id": skill_id, "revision": revision})

        report = SkillLibrary(task_id=request.ctx.scenario.task_id, protocol_id=request.ctx.scenario.protocol_id,
                              skills=library[-self.settings.max_skills:], operations=operations)
        return publish(request, SKILL_LIBRARY, report.model_dump(mode="json"))


def validate_skill_distillation(config: AppConfig, leaves: set[str]) -> None:
    if UPDATE_CONFIG not in leaves:
        raise ValueError("evorec_periodic_skills emits skill patches that need a skill-library updater")


class EvoRecSearchConfig(Contract):
    patience: int = Field(default=10, ge=1)


class EvoRecSearchPolicy(GreedySearchPolicy):
    def __init__(self, services: MethodServices):
        super().__init__(services)
        self.settings = services.method_config("evorec_plateau", EvoRecSearchConfig)

    def should_stop(self, round_number: int) -> str | None:
        champion = self.services.store.get("champion")
        if champion and round_number - int(champion["round_id"]) >= self.settings.patience:
            return "no_improvement"
        return None
