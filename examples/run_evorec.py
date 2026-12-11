"""Run evorec on HSTU / Beauty using OpenRSE. Adapted from PR #7."""
from __future__ import annotations

"""EvoRec skill distillation from the framework's recorded experiment trajectories."""

import ast
from openrse.proposal.methods.generation import EvidenceReasoningGenerator
from openrse.proposal.interfaces import complete
from openrse.tasks.base import InvalidProposalAction

from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
import re
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, create_model, model_validator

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
        references = {row["experiment_id"]: row["references"] for row in batch}
        cited_skill = create_model("CitedSkill", __base__=Skill,
            evidence=(list[Literal[tuple(references)]], Field(min_length=1, max_length=20)))
        response_type = create_model("CitedSkillBatch", __base__=SkillBatch,
            skills=(list[cited_skill], Field(max_length=4)))
        response = SkillBatch.model_validate(self.services.reasoner.complete("evorec_distill_skills", {
            "objective": ctx.scenario.goal,
            "trajectories": batch, "allowed_evidence_ids": list(references),
            "active_skills": [skill.model_dump(mode="json") for skill in load_library(ctx)],
            "instruction": (
                "Extract reusable procedures for research, engineering or diagnosis from the supplied "
                "trajectories. Describe when each applies, how to perform it and what to verify. "
                "Cite the exact experiment_id values in evidence. Mark tentative lessons as conditional "
                "and preserve failed and neutral evidence. Return an empty list when the evidence "
                "does not support a reusable procedure. A refined skill should include any still-valid "
                "steps from its previous version."
            ),
        }, response_type))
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


"""Retrieve recent trajectories and relevant research skills for new proposals."""

from openrse.contracts import KnowledgeBundle, KnowledgeSource, ResearchFeedback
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


class EvoRecProposalConfig(Contract):
    review_constraints: bool = False
    review_parent_behavior: bool = False


def review_proposal_constraints(reasoner, batch, constraints):
    # Bind findings to this batch and the actual rules in the resolved scope.
    finding = create_model("ConstraintFinding", __base__=Contract,
        proposal_id=(Literal[tuple(p.proposal_id for p in batch.proposals)], ...),
        constraint=(Literal[tuple(constraints)], ...),
        conflict=(str, Field(min_length=1, max_length=600)))
    review = create_model("ConstraintReview", __base__=Contract, findings=(list[finding], ...))
    result = complete(reasoner, "review_proposal_constraints", {
        "constraints": constraints, "proposals": batch.model_dump(mode="json")["proposals"],
        "instructions": "Identify explicit conflicts between a proposed intervention and a listed hard constraint, "
                        "including controls enforced through source code. Historical feedback is advisory. "
                        "Distinguish changing a control from observing its realized value. "
                        "Ignore speculative implementation difficulties. Return empty findings if compliant.",
    }, review, review)
    return [f.model_dump() for f in result.findings]


def review_parent_behavior(reasoner, batch, entries):
    """Only a source-backed contradiction can disqualify a parent-behavior premise."""
    @model_validator(mode="after")
    def verify_quote(finding):
        if finding.quote not in entries[finding.entry]["body"]:
            raise ValueError("Quote exactly one contiguous fragment of the named parent source.")
        return finding

    finding = create_model("ParentFinding", __base__=Contract, __validators__={"verify_quote": verify_quote},
        proposal_id=(Literal[tuple(p.proposal_id for p in batch.proposals)], ...),
        entry=(Literal[tuple(entries)], ...), quote=(str, Field(min_length=5, max_length=500)),
        conflict=(str, Field(min_length=1, max_length=600)))
    review = create_model("ParentReview", __base__=Contract, findings=(list[finding], ...))
    result = complete(reasoner, "review_parent_behavior", {
        "entries": entries, "proposals": batch.model_dump(mode="json")["proposals"],
        "instructions": "For each proposal locate the executed parent operation that would change and compare its actual value. "
            "Flag an intervention only when source directly contradicts its premise or already performs "
            "the same effective operation with the same value. Cite an exact contiguous source quote. "
            "Changing an existing setting to a different value is a valid experiment. A missing line in "
            "an excerpt or uncertainty about performance is insufficient. Return empty findings if consistent.",
    }, review, review)
    return [f.model_dump() for f in result.findings]


class EvoRecProposalGenerator(EvidenceReasoningGenerator):
    """Review EvoRec proposals without changing the shared generator."""
    def __call__(self, request):
        settings = self.services.method_config("generate_proposals.evorec_reviewed", EvoRecProposalConfig)
        constraints = request.scope.constraints if settings.review_constraints else []
        entries = {name: dict(entry) for item in request.knowledge.diagnostics
                   if settings.review_parent_behavior and item.kind == "parent_entrypoint_source"
                   for name, entry in item.values.items()}
        # Read the actual entrypoint before bounding its excerpt; missing text is not evidence of absence.
        if request.ctx.champion:
            root = request.ctx.champion.artifacts.workspace.resolve()
            for entry, evidence in entries.items():
                filename, _, function = entry.partition(":")
                path = (root / filename).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    continue
                body = path.read_text(errors="replace")
                if function:
                    try:
                        node = next(n for n in ast.walk(ast.parse(body))
                                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function)
                        body = "\n".join(body.splitlines()[node.lineno - 1:node.end_lineno])
                    except (SyntaxError, StopIteration):
                        continue
                evidence["body"] = body if len(body) <= 8000 else body[:3900] + "\n... omitted ...\n" + body[-3900:]
                evidence["truncated"] = len(body) > 8000
        for attempt in (1, 2):
            batch = super().__call__(request)
            findings = review_proposal_constraints(self.reasoner, batch, constraints) if constraints else []
            if constraints:
                self.services.store.add_event("proposal_constraint_review", {
                    "round_id": request.ctx.round_id, "attempt": attempt, "findings": list(findings),
                    "proposal_ids": [p.proposal_id for p in batch.proposals]})
            if entries:
                conflicts = review_parent_behavior(self.reasoner, batch, entries)
                self.services.store.add_event("proposal_parent_review", {
                    "round_id": request.ctx.round_id, "attempt": attempt, "findings": conflicts})
                findings.extend(conflicts)
            if not findings:
                return batch
            correction = ResearchFeedback(kind="proposal_review",
                summary="Replace conflicting interventions; preserve compliant candidates and hard constraints. "
                        "Choose another evidence-grounded hypothesis if necessary. Never infer absence from omitted source.",
                values={"previous_batch": batch.model_dump(mode="json"), "constraint_conflicts": findings})
            request = replace(request, knowledge=request.knowledge.model_copy(
                update={"diagnostics": [*request.knowledge.diagnostics, correction]}))
        raise InvalidProposalAction("Proposals still conflict with reviewed constraints or parent behavior")


# Execution hints are opt-in for this paper; shared framework prompts stay unchanged.
class _PaperRunner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, task):
        if task.role == "repo_analyzer":
            task = task.model_copy(update={"context": {
                **task.context,
                "implementation_phase": "Pre-implementation: inspect whether the planned change can be made. "
                    "An unchanged checkout or absent proposed behavior is expected; the next step implements it. "
                    "Report a blocker only when the plan cannot be implemented under its frozen constraints.",
            }})
        return self.delegate.run(task)


class _PaperCheckReasoner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def complete(self, task, payload, response_type):
        if task in {"resolve_intent_check", "repair_intent_check",
                    "resolve_mechanism_check", "repair_mechanism_check"}:
            import inspect
            from openrse.execution.check_runner import execution_record
            payload = {**payload, "checker_runtime_interface": {
                "argv1": "Read packet=json.load(open(sys.argv[1])). Candidate, parent and check_helper "
                    "are top-level keys; inputs exists only in the design-time request.",
                "execution_record": "check_helper.execution_record" + str(inspect.signature(execution_record)),
                "measurement": "For subprocesses pass CompletedProcess or the caught exception to execution_record. "
                    "For in-process measurements execute the function first; only after success append "
                    "{'name': measurement_name, 'role': 'measurement', 'completed': True, 'timed_out': False, "
                    "'returncode': None, 'exception_type': None}. Record caught exceptions with execution_record. "
                    "Never pass None as a process result; check_helper has no observe_call helper.",
            }}
        return self.delegate.complete(task, payload, response_type)


def _register_execution_hints(registry):
    from dataclasses import replace
    for harness, capability in (("mini_swe", "code"), ("mini_swe", "reason"), ("direct_llm", "reason")):
        base = registry.harnesses.factories[harness, capability][1]
        def configured(services, request, method, base=base):
            bound = base(services, request, method)
            return replace(bound, runner=_PaperRunner(bound.runner),
                           reasoner=_PaperCheckReasoner(bound.reasoner))
        registry.harnesses.register("evorec_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register("generate_proposals", "evorec_reviewed", EvoRecProposalGenerator,
        capability="reason", config_type=EvoRecProposalConfig,
        config_key="generate_proposals.evorec_reviewed",
        description="Generate and review EvoRec proposals against constraints and parent source.")

    registry.register(
        "distill_experience", "evorec_periodic_skills", EvoRecPeriodicSkills,
        capability="reason", budget_group="feedback",
        config_type=EvoRecDistillConfig, config_key=DISTILL_CONFIG, validator=validate_skill_distillation,
        description="Distill evidence-linked skill patches from a verdict-balanced trajectory window.",
    )
    registry.register(
        "apply_update", "evorec_skill_library", EvoRecSkillLibrary, capability="program",
        config_type=EvoRecLibraryConfig, config_key=UPDATE_CONFIG,
        description="Update the versioned skill library and apply ordinary context-memory updates.",
    )
    registry.register_policy(
        "evorec_plateau", EvoRecSearchPolicy, config_type=EvoRecSearchConfig,
        description="Promote greedily and stop after a configured number of rounds without improvement.",
    )
    registry.register(
        "retrieve_knowledge", "evorec_knowledge", EvoRecKnowledge, capability="program",
        description="Retrieve relevant research skills and past experiment trajectories.",
    )


def paper_registry():
    from openrse.methods import build_registry
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'run_root': '../../runs',
 'proposal_count': 1,
 'max_execution_attempts': 2,
 'search_policy': 'evorec_plateau',
 'scenario': {'task_id': 'hstu-evorec',
              'adapter': 'hstu',
              'goal': 'Improve full-catalog Beauty NDCG@10 by evolving the HSTU training recipe and '
                      'reusable research skills.',
              'source_mode': 'source',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'command_timeout': 43200,
              'execution': {'max_epochs': 50, 'initialization': 'fresh'},
              'constraints': ['Apply engineering skills from the active evorec_skills capability when '
                              'they fit the proposed code change.',
                              'Apply diagnosis skills from the active evorec_skills capability when '
                              'their conditions match a measured failure.',
                              "Record the skill ID and what it changed in the agent's evidence when "
                              'applying a skill.']},
 'methods': {'retrieve_knowledge': ['task_diagnostics', 'evorec_knowledge'],
             'generate_proposals': 'evorec_reviewed',
             'build_plan': 'training_plan',
             'analyze_result': ['effect_analysis', 'hypothesis_analysis'],
             'distill_experience': 'evorec_periodic_skills',
             'apply_update': 'evorec_skill_library'},
 'method_configs': {'generate_proposals.evorec_reviewed': {'review_constraints': True, 'review_parent_behavior': True},
                    'distill_experience.evorec_periodic_skills': {'interval': 5, 'sample_size': 4},
                    'apply_update.evorec_skill_library': {'similarity_threshold': 0.6, 'max_skills': 20},
                    'evorec_plateau': {'patience': 10}},
 'harnesses': {'retrieve_knowledge.task_diagnostics': 'mini_swe',
               'generate_proposals.evorec_reviewed': 'direct_llm',
               'select_proposal.model_estimate': 'direct_llm',
               'build_plan.training_plan': 'direct_llm',
               'analyze_result.hypothesis_analysis': 'direct_llm',
               'distill_experience.evorec_periodic_skills': 'direct_llm'},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 8192,
           'timeout_seconds': 180},
 'budget': {'max_rounds': 6, 'wall_time_seconds': 172800}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "evorec_" + _harness


def main():
    """Start this paper method using its embedded TASK configuration."""
    import argparse
    import copy
    import json
    import os
    from pathlib import Path
    from uuid import uuid4
    from openrse.config import _resolve_task
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.tasks.autorse.prepare import task_interpreter

    parser = argparse.ArgumentParser(description=TASK["scenario"]["goal"])
    parser.add_argument("--check", action="store_true", help="Validate method configuration without training")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model", default=os.environ.get("OPENRSE_MODEL"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = _resolve_task(copy.deepcopy(TASK), root / "configs" / "tasks")
    config.scenario.python = task_interpreter(root, config.scenario.python)
    if args.model:
        config.model.model_name = args.model
    registry = paper_registry()
    selected = registry.selected(config)
    if args.check:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return
    run_dir = args.run_dir or config.run_root / (config.scenario.task_id + "-" + uuid4().hex[:8])
    report = ResearchOrchestrator(config, run_dir, registry=registry).run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("controller_status") == "partial":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
