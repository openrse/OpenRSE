"""Run tbye on HSTU / Beauty using OpenRSE. Adapted from PR #7."""
from __future__ import annotations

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
        registry.harnesses.register("tbye_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register(
        "generate_proposals", "tbye_batch", TbyeBatchGenerator, capability="reason",
        config_type=TbyeBatchConfig, config_key=BATCH_CONFIG,
        description="Generate short-trial candidates from editable source and past probe evidence.",
    )
    registry.register(
        "select_proposal", "tbye_screening", TbyeProbeSelector, capability="program",
        validator=validate_tbye_screening,
        description="Rank equal-budget probes and freeze the winning formal training plan.",
    )
    registry.register_policy(
        "tbye_promotion", TbyePromotionPolicy, config_type=TbyePromotionConfig,
        description="Promote measured formal candidates above a configurable gain margin.",
    )


def paper_registry():
    from openrse.methods import build_registry
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'run_root': '../../runs',
 'proposal_count': 3,
 'max_execution_attempts': 2,
 'probe_selection': 'implementation',
 'search_policy': 'tbye_promotion',
 'scenario': {'task_id': 'hstu-tbye',
              'adapter': 'hstu',
              'goal': 'Improve full-catalog Beauty NDCG@10 by screening independent HSTU training recipe '
                      'changes.',
              'source_mode': 'source',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'command_timeout': 43200,
              'execution': {'max_epochs': 50, 'initialization': 'fresh'},
              'probe_execution': {'max_optimizer_steps': 32, 'initialization': 'fresh'}},
 'methods': {'retrieve_knowledge': ['task_diagnostics', 'historical_experience'],
             'generate_proposals': 'tbye_batch',
             'select_proposal': 'tbye_screening',
             'build_plan': 'training_plan',
             'analyze_result': 'effect_analysis',
             'distill_experience': 'facts_only',
             'apply_update': 'context_memory'},
 'method_configs': {'generate_proposals.tbye_batch': {'max_source_files': 6, 'history_rounds': 4},
                    'tbye_promotion': {'min_gain': 0.0001}},
 'harnesses': {'retrieve_knowledge.task_diagnostics': 'mini_swe',
               'generate_proposals.tbye_batch': 'direct_llm',
               'build_plan.training_plan': 'direct_llm'},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 8192,
           'timeout_seconds': 180},
 'budget': {'max_rounds': 2, 'wall_time_seconds': 172800}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "tbye_" + _harness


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
