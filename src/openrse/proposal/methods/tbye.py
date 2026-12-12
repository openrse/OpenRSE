"""Proposal and promotion methods for ranking-scored short trials."""

from dataclasses import replace

from pydantic import Field

from openrse.contracts import (
    AppConfig, Contract, ExperimentPlan, ExperimentResult, KnowledgeSource,
    ProposalBatch, ResearchContext, ResearchFeedback, Selection,
)
from openrse.methods import MethodServices
from openrse.orchestrator import GreedySearchPolicy
from openrse.proposal.interfaces import GenerateInput, SelectInput
from openrse.proposal.methods.generation import EvidenceReasoningGenerator
from openrse.proposal.methods.selection import ProbeScreeningSelector
from openrse.runtime.workspace import file_digest
from openrse.tasks import get_adapter


BATCH_CONFIG = "generate_proposals.tbye_batch"


class TbyeBatchConfig(Contract):
    max_source_files: int = Field(default=6, ge=1, le=20)
    history_rounds: int = Field(default=4, ge=1, le=20)


class TbyeBatchGenerator(EvidenceReasoningGenerator):
    """Propose independent edits using the parent source and prior trial rankings."""

    def __init__(self, services: MethodServices):
        super().__init__(services)
        self.settings = services.method_config(BATCH_CONFIG, TbyeBatchConfig)

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        ctx = request.ctx
        parent = ctx.champion.artifacts.workspace if ctx.champion else ctx.scenario.repository
        layout = self.adapter.source_layout(ctx.scenario)
        files = self.adapter.editable_files(ctx.scenario, parent, suffixes={".py", ".json", ".yaml"})
        sources = []
        for relative in sorted(files)[:self.settings.max_source_files]:
            path = files[relative]
            with path.open(encoding="utf-8", errors="replace") as source:
                excerpt = source.read(2400)
            sources.append(KnowledgeSource(
                source=f"editable:{relative}", sha256=file_digest(path), excerpt=excerpt,
                conditions="Excerpt of the current parent's editable source.",
            ))

        feedback = []
        through = int(ctx.round_id)
        for number in range(max(1, through - self.settings.history_rounds), through):
            prior = self.services.store.get(f"probe_selection:{number:03d}", {})
            if not prior.get("candidates"):
                continue
            candidates = []
            for experiment_id, row in prior["candidates"].items():
                plan = self.services.store.get(f"execution_plan:{experiment_id}", {})
                proposal = plan.get("proposal", {})
                candidates.append({
                    "proposal_id": row["proposal_id"], "status": row["status"],
                    "hypothesis": proposal.get("hypothesis"), "change_object": proposal.get("change_object"),
                    "score": row.get("metrics", {}).get(ctx.scenario.metric), "reference": row.get("reference"),
                })
            feedback.append(ResearchFeedback(
                kind="short_trial", summary=f"Candidate screening results from round {number:03d}.",
                evidence=prior.get("evidence", []),
                values={"metric": ctx.scenario.metric, "candidates": candidates},
            ))
        scope = request.scope.model_copy(update={"constraints": [*request.scope.constraints,
            "Propose independent edits against the same parent. Each candidate should change one "
            "mechanism and identify the expected ranking effect and how to verify the edit. "
            "Use prior short-trial outcomes to avoid repeating unsuccessful hypotheses. "
            "Leave training budgets, initialization, dataset and scorer under controller control.",
            f"Preserve the task's protected paths {layout.get('protected_paths', [])}.",
        ]})
        knowledge = request.knowledge.model_copy(update={
            "sources": [*request.knowledge.sources, *sources],
            "diagnostics": [*request.knowledge.diagnostics, *feedback],
        })
        return super().__call__(replace(request, scope=scope, knowledge=knowledge))


def validate_tbye_screening(config: AppConfig, _leaves: set[str]) -> None:
    scenario = config.scenario
    if scenario.source_mode != "source" or config.probe_selection != "implementation":
        raise ValueError("tbye_screening requires source mode and measured implementation reuse")
    formal, probe = scenario.execution, scenario.probe_execution
    mode = scenario.training_mode
    if mode == "task_default":
        mode = getattr(get_adapter(scenario.adapter), "default_training_mode", "retrain")
    if (mode == "fixed_checkpoint" or formal.initialization not in (None, "fresh")
            or probe.initialization not in (None, "fresh")):
        raise ValueError("tbye_screening requires fresh training for both probes and formal runs")
    # These adapter controls change the training recipe rather than its duration.
    if (probe.entrypoint not in (None, formal.entrypoint)
            or probe.training_user_limit not in (None, formal.training_user_limit)
            or any(formal.parameters.get(key) != value or type(formal.parameters.get(key)) is not type(value)
                   for key, value in probe.parameters.items())):
        raise ValueError("tbye_screening cannot use probe-only recipe or training-population overrides")


class TbyeProbeSelector(ProbeScreeningSelector):
    """Rank probes with the built-in selector and freeze the winner's formal recipe."""

    def __init__(self, services: MethodServices):
        super().__init__(services)

    def __call__(self, request: SelectInput) -> Selection:
        selection = super().__call__(request)
        ctx = request.ctx
        store = self.services.store
        probe = ExperimentPlan.model_validate(store.get(f"execution_plan:{selection.probe_experiment_id}"))
        # Keep the measured intervention and the task's formal controls. The
        # native execution flow reuses the checked source, then retrains it.
        execution = ctx.scenario.execution.model_copy(update={
            "parameters": probe.details.execution.parameters,
            "entrypoint": probe.details.execution.entrypoint or ctx.scenario.execution.entrypoint,
            "initialization": "fresh",
        })
        formal = probe.model_copy(update={
            "experiment_id": f"exp-{ctx.round_id}",
            "kind": "formal",
            "constraints": ctx.scenario.constraints,
            "details": probe.details.model_copy(update={"execution": execution}),
            "probe_experiment_id": selection.probe_experiment_id,
            "probe_code_version": selection.probe_code_version,
        })
        key = f"selected_formal_plan:{ctx.round_id}:{selection.proposal_id}"
        value = formal.model_dump(mode="json")
        if not store.put_once(key, value) and store.get(key) != value:
            raise ValueError("The formal plan differs from the previously selected probe")
        return selection


class TbyePromotionConfig(Contract):
    min_gain: float = Field(default=1e-4, ge=0, strict=True)


class TbyePromotionPolicy(GreedySearchPolicy):
    """Promote measured formal candidates only when they clear the margin."""

    def __init__(self, services: MethodServices):
        super().__init__(services)
        self.settings = services.method_config("tbye_promotion", TbyePromotionConfig)

    def settle_trial(self, ctx: ResearchContext, result: ExperimentResult, round_number: int) -> None:
        if result.kind == "formal":
            scenario = ctx.scenario
            self.services.store.update_champion(
                result.model_dump(mode="json"), scenario.direction, scenario.metric,
                scenario.protocol_id, min_gain=self.settings.min_gain,
            )
