"""Retrieve recent trajectories and relevant research skills for new proposals."""

from openrse.contracts import KnowledgeBundle, KnowledgeSource, ResearchFeedback
from openrse.evolution.methods.evorec import load_library, recent_trajectories, skill_words
from openrse.methods import MethodServices
from openrse.proposal.interfaces import KnowledgeInput


COMMON_WORDS = {"a", "an", "and", "by", "for", "in", "of", "on", "the", "to", "when", "with"}


class EvoRecKnowledge:
    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        ctx = request.ctx
        records = recent_trajectories(self.store, ctx, int(ctx.round_id) - 1, 5)
        context = skill_words(ctx.scenario.goal)
        if ctx.previous_trial:
            context |= skill_words(f"{ctx.previous_trial.change_object} {ctx.previous_trial.hypothesis}")
        context -= COMMON_WORDS
        ranked = [(len(context & skill_words(f"{skill.name} {skill.applies_to}")), skill)
                  for skill in reversed(load_library(ctx)) if skill.scope == "research"]
        skills = [skill for overlap, skill in sorted(ranked, key=lambda row: -row[0]) if overlap][:4]
        sources = [KnowledgeSource(
            source=f"evorec:{skill.skill_id}:v{skill.revision}",
            excerpt=f"{skill.name}\n{skill.procedure}\nSupporting experiments {', '.join(skill.evidence)}",
            conditions=skill.applies_to,
        ) for skill in skills]
        if sources:
            self.store.add_event("evorec_skills_retrieved", {
                "round_id": ctx.round_id, "consumer": "proposal",
                "skills": [source.source for source in sources],
            })
        return KnowledgeBundle(sources=sources, diagnostics=[ResearchFeedback(
            kind="trajectory", summary=(
                "Use the recorded verdicts to inform new hypotheses. Prefer an alternative justified "
                "direction when recent rounds repeatedly explored the same target."
            ),
            evidence=row["references"], values=row,
        ) for row in records])
