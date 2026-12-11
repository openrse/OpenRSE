"""Run virtualmle on HSTU / Beauty using OpenRSE. Adapted from PR #5."""
from __future__ import annotations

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


"""Evidence-grounded reflection, cognition distillation and idempotent publication."""
from dataclasses import replace
from pathlib import Path
from typing import Literal
from pydantic import Field, create_model
from openrse.contracts import CapabilityUpdate, DistilledExperience, ResearchInsight, UpdateReceipt
from openrse.evolution.interfaces import DistillInput, UpdateInput
from openrse.evolution.methods.updates import ContextMemoryUpdater, combine_updates
from openrse.methods import MethodServices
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
        registry.harnesses.register("virtualmle_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register("distill_experience", "virtualmle_reflection", ReflectionDistiller,
        capability="reason", budget_group="feedback", config_type=VirtualMLEConfig,
        config_key="virtualmle", validator=validate_memory_consumer,
        description="Grounded per-trial reflection and end-of-session cognition.")
    registry.register("apply_update", "virtualmle_memory", MemoryUpdater, capability="program",
        version="2", config_type=VirtualMLEConfig, config_key="virtualmle", validator=validate_memory_consumer,
        description="Publish attributed short memory and conditional long memory idempotently.")
    registry.register("retrieve_knowledge", "virtualmle_memory", HierarchicalMemory, capability="reason",
        config_type=VirtualMLEConfig, config_key="virtualmle",
        description="Task diagnostics plus short trajectory and condition-matched portable cognition.")


def paper_registry():
    from openrse.methods import build_registry
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'run_root': '../../runs',
 'proposal_count': 1,
 'agent_step_limit': 30,
 'agent_timeout': 600,
 'scenario': {'task_id': 'hstu-virtualmle',
              'adapter': 'hstu',
              'goal': 'Improve Beauty validation NDCG@10 using trial reflection and hierarchical tuning '
                      'memory.',
              'source_mode': 'source',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'command_timeout': 43200,
              'constraints': ['Use validation evidence only; preserve data preparation and the scorer.',
                              'State one primary hypothesis per trial; distinguish causal hypotheses '
                              'from measurements.',
                              'Full-data comparison: all available training users, maximum 50 epochs '
                              'with the original early stopping. Preserve shared resource controls; do '
                              'not add a user subset or optimizer-step cap.'],
              'execution': {'max_epochs': 50, 'initialization': 'fresh'}},
 'methods': {'retrieve_knowledge': 'virtualmle_memory',
             'generate_proposals': 'evidence_reasoning',
             'select_proposal': 'model_estimate',
             'build_plan': 'training_plan',
             'analyze_result': 'effect_analysis',
             'distill_experience': 'virtualmle_reflection',
             'apply_update': 'virtualmle_memory'},
 'harnesses': {'retrieve_knowledge.virtualmle_memory': 'direct_llm',
               'generate_proposals.evidence_reasoning': 'direct_llm',
               'select_proposal.model_estimate': 'direct_llm',
               'build_plan.training_plan': 'direct_llm',
               'analyze_repository.default': 'mini_swe',
               'implement_and_check.default': 'mini_swe',
               'distill_experience.virtualmle_reflection': 'direct_llm'},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 8192,
           'timeout_seconds': 180},
 'budget': {'max_rounds': 2,
            'max_calls': 200,
            'max_calls_per_round': 100,
            'max_cost': 5,
            'wall_time_seconds': 259200},
 'method_configs': {'virtualmle': {'backbone': 'hstu',
                                   'context_tags': ['sequential_recommendation'],
                                   'short_window': 8,
                                   'long_memory_paths': []}}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "virtualmle_" + _harness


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
