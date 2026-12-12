"""Offline workflow checks for the two opt-in paper configurations."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from openrse.config import load_config
from openrse.contracts import (
    AgentTaskResult, ArtifactBundle, ExperimentPlan, ExperimentResult, ImplementationResult,
    KnowledgeBundle, PlanDetails, ProposalSpec, ResearchContext, ScopeSpec, TrainingResult,
)
from openrse.evolution.flow import EvolutionModule
from openrse.evolution.methods.evorec import balanced_batch, load_library
from openrse.execution.flow import ExecutionModule
from openrse.execution.interfaces import CandidateFailure
from openrse.methods import MethodServices, build_registry
from openrse.orchestrator import ResearchOrchestrator
from openrse.proposal.flow import ProposalModule
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput
from openrse.proposal.methods.selection import ProbeSelectionError
from openrse.proposal.steps import GenerateProposalsStep, RetrieveKnowledgeStep
from openrse.runtime.workspace import source_digest
from openrse.store import RunStore


TASK_CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "tasks"


def proposal(name):
    return ProposalSpec(proposal_id=name, hypothesis=f"Change {name} to improve ranking",
                        change_object=name, expected_impact="Better ranking", verification="Inspect the intervention")


class OfflineHarness:
    """Respond at the provider and runner boundaries; exercise actual harness binding."""

    def __init__(self, **responses):
        self.responses = responses
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        values = self.responses[task]
        return response_type.model_validate(values(payload) if callable(values) else values)

    def run(self, request):
        task = request.goal.split(". ", 1)[0].removeprefix("Perform ")
        payload = json.loads((request.workspace / "input.json").read_text())
        answer = self.complete(task, payload, request.response_type)
        return AgentTaskResult(task_id=request.task_id, status="success", data={"result": answer.model_dump()})


class FixtureAdapter:
    def source_layout(self, scenario):
        return {"protected_paths": ["scorer.py"]}

    def editable_files(self, scenario, workspace, *, suffixes=None):
        return {"candidate.py": workspace / "candidate.py"}

    def required_artifacts(self):
        return []


def fixture_config(paper, root):
    config = load_config(TASK_CONFIGS / f"hstu_{paper}.yaml")
    source = root / "initial-source"
    source.mkdir()
    (source / "candidate.py").write_text("setting = 'parent'\n", encoding="utf-8")
    (source / "scorer.py").write_text("FIXED_SCORER = True\n", encoding="utf-8")
    config.scenario.repository = source
    config.scenario.task_manifest = None
    config.prepare_root = None
    return config


def measured(ctx, name, score, *, kind="formal", success=True):
    source = ctx.scenario.repository
    version = source_digest(source)
    return ExperimentResult(
        experiment_id=name, round_id=ctx.round_id, kind=kind, protocol_id=ctx.scenario.protocol_id,
        status="success" if success else "failed", checks_passed=success,
        disposition="measured" if success else "infeasible",
        metrics={ctx.scenario.metric: score} if success else {}, code_version=version,
        artifacts=ArtifactBundle(workspace=source), error=None if success else "Fixture failed its check.",
    )


def initial_context(config, store, score=0.5):
    baseline_ctx = ResearchContext(run_dir=store.run_dir, round_id="000", scenario=config.scenario)
    baseline = measured(baseline_ctx, "baseline", score, kind="baseline")
    store.update_champion(baseline.model_dump(mode="json"), config.scenario.direction,
                          config.scenario.metric, config.scenario.protocol_id)
    return baseline_ctx.model_copy(update={"round_id": "001", "champion": baseline})


@pytest.mark.parametrize("path", sorted(TASK_CONFIGS.glob("*.yaml")), ids=lambda path: path.stem)
def test_configuration_resolves_all_steps(path):
    config = load_config(path)
    assert len(build_registry().selected(config)) == 13


@pytest.mark.parametrize("harness_name", ["direct_llm", "mini_swe"])
def test_tbye_batches_have_editable_source_and_prior_probe_evidence(tmp_path, harness_name):
    config = fixture_config("tbye", tmp_path)
    config.harnesses["generate_proposals.tbye_batch"] = harness_name
    harness = OfflineHarness(generate_proposals={"proposals": [
        proposal(name).model_dump() for name in ("regularization", "sampler", "schedule")
    ]})
    registry = build_registry()
    registry.selected(config)
    with RunStore(tmp_path / "run") as store:
        ctx = initial_context(config, store).model_copy(update={"round_id": "002"})
        store.set("probe_selection:001", {"evidence": ["result:probe-001-0"], "candidates": {
            "probe-001-0": {"proposal_id": "schedule", "status": "success",
                            "metrics": {ctx.scenario.metric: 0.25}, "reference": "result:probe-001-0"},
        }})
        store.set("execution_plan:probe-001-0", {"proposal": proposal("schedule").model_dump()})
        services = MethodServices(config, store, harness, runner=harness, adapter=FixtureAdapter())
        request = GenerateInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id), KnowledgeBundle(), 3)
        batch = GenerateProposalsStep(services, registry).run(request)
        assert len(batch.proposals) == 3
        payload = harness.calls[0][1]
        assert [item["source"] for item in payload["knowledge"]["sources"]] == ["editable:candidate.py"]
        assert "setting = 'parent'" in payload["knowledge"]["sources"][0]["excerpt"]
        assert "scorer.py" in payload["scope"]["constraints"][-1]
        prior = payload["knowledge"]["diagnostics"][0]["values"]["candidates"][0]
        assert prior["score"] == 0.25 and prior["hypothesis"] == proposal("schedule").hypothesis


class FixtureAnalysis:
    def __init__(self, services):
        pass

    def __call__(self, request):
        return AgentTaskResult(task_id=request.task_id, status="success", data={"result": {
            "decision": "ready", "summary": "Editable source is present", "evidence": ["candidate.py"],
        }})


class FixtureImplementation(FixtureAnalysis):
    def __call__(self, request):
        name = request.plan.proposal.proposal_id
        if name.startswith("invalid"):
            raise CandidateFailure({"message": "Fixture intervention failed."})
        if request.plan.kind == "probe":
            (request.workspace / "candidate.py").write_text(f"setting = {name!r}\n", encoding="utf-8")
        return ImplementationResult(checks_passed=True, code_version=source_digest(request.workspace))


class FixtureTraining(FixtureAnalysis):
    def __call__(self, request):
        path = request.directory / "fixture-training.log"
        path.write_text("Offline fixture\n", encoding="utf-8")
        return TrainingResult(log=str(path))


class FixtureEvaluation(FixtureAnalysis):
    def __call__(self, request):
        return {request.ctx.scenario.metric: 0.25 if request.plan.proposal.proposal_id == "first" else 0.4}


@pytest.mark.parametrize("names", [("first", "second", "invalid"), ("invalid1", "invalid2", "invalid3")])
def test_tbye_screening_and_formal_source_handoff(tmp_path, names):
    config = fixture_config("tbye", tmp_path)
    config.methods.retrieve_knowledge = "historical_experience"
    del config.harnesses["retrieve_knowledge.task_diagnostics"]
    registry = build_registry()
    for step, implementation in (
        ("analyze_repository", FixtureAnalysis), ("implement_and_check", FixtureImplementation),
        ("run_training", FixtureTraining), ("evaluate", FixtureEvaluation),
    ):
        registry.register(step, "fixture", implementation, capability="program")
        setattr(config.methods, step, "fixture")
    harness = OfflineHarness(
        generate_proposals={"proposals": [proposal(name).model_dump() for name in names]},
        build_plan={"implementation_task": "Set the chosen candidate's value", "execution": {"max_epochs": 1}},
    )
    with RunStore(tmp_path / "run") as store:
        ctx = initial_context(config, store)
        services = MethodServices(config, store, harness, adapter=FixtureAdapter())
        execution = ExecutionModule(services, registry)
        policy = registry.bind_policy(config.search_policy, services)
        module = ProposalModule(replace(services, run_experiment=execution.run), registry)
        if names[0].startswith("invalid"):
            with pytest.raises(ProbeSelectionError, match="All measured probes failed") as error:
                module.run(ctx)
            assert len(error.value.evidence) == 3
            assert store.get(f"selected_formal_plan:{ctx.round_id}:{names[0]}") is None
            return

        plan = module.run(ctx)
        assert plan.proposal.proposal_id == "second"
        assert plan.probe_experiment_id == "probe-001-1"
        assert plan.details.execution.max_optimizer_steps is None
        assert plan.details.execution.max_epochs == config.scenario.execution.max_epochs
        assert plan.details.execution.initialization == "fresh"
        assert module.run(ctx) == plan
        probe_plans = [store.get(f"execution_plan:probe-001-{index}") for index in range(3)]
        assert all(probe["details"]["execution"]["max_optimizer_steps"] == 32 for probe in probe_plans)
        assert all(probe["details"]["execution"]["max_epochs"] is None for probe in probe_plans)
        assert store.get("result:probe-001-2")["status"] == "failed"
        assert sum(task == "build_plan" for task, _ in harness.calls) == 3
        formal = execution.run(plan, ctx)
        assert formal.status == "success", formal.error
        assert formal.evaluated_code_version == plan.probe_code_version
        assert formal.attempts[-1].evidence["selected_probe"]["experiment_id"] == plan.probe_experiment_id
        policy.settle_trial(ctx, formal, 1)
        assert store.get("champion")["experiment_id"] == "baseline"


@pytest.mark.parametrize("direction, sign", [("max", 1), ("min", -1)])
def test_tbye_promotion_uses_direction_margin_and_formal_results(tmp_path, direction, sign):
    config = fixture_config("tbye", tmp_path)
    config.scenario.direction = direction
    config.method_configs["tbye_promotion"]["min_gain"] = 0.125
    with RunStore(tmp_path / "run") as store:
        ctx = initial_context(config, store)
        policy = build_registry().bind_policy(config.search_policy, MethodServices(config, store, None))
        for result in (measured(ctx, "probe", 0.5 + sign * 0.25, kind="probe"),
                       measured(ctx, "tie-margin", 0.5 + sign * 0.125),
                       measured(ctx, "infeasible", 0.5 + sign * 0.25, success=False)):
            policy.settle_trial(ctx, result, 1)
            assert store.get("champion")["experiment_id"] == "baseline"
        policy.settle_trial(ctx, measured(ctx, "better", 0.5 + sign * 0.25), 1)
        assert store.get("champion")["experiment_id"] == "better"


def record_trial(config, store, ctx, *, score, success=True):
    experiment = f"exp-{ctx.round_id}"
    plan = ExperimentPlan(
        experiment_id=experiment, round_id=ctx.round_id, parent_id=ctx.champion.experiment_id,
        protocol_id=ctx.scenario.protocol_id,
        proposal=proposal("ranking"), details=PlanDetails(implementation_task="Offline fixture"),
    )
    result = measured(ctx, experiment, score, success=success)
    store.set(f"execution_plan:{experiment}", plan.model_dump(mode="json"))
    store.set(f"result:{experiment}", result.model_dump(mode="json"))
    ResearchOrchestrator(config, ctx.run_dir)._record_trial(store, ctx, plan, result)
    return result


@pytest.mark.parametrize("harness_name", ["direct_llm", "mini_swe"])
def test_evorec_periodic_publication_and_retrieval(tmp_path, harness_name):
    config = fixture_config("evorec", tmp_path)
    config.harnesses["distill_experience.evorec_periodic_skills"] = harness_name
    config.methods.retrieve_knowledge = "evorec_knowledge"
    del config.harnesses["retrieve_knowledge.task_diagnostics"]

    def distill(payload):
        records = payload["trajectories"]
        assert len(records) == 4
        assert {row["verdict"] for row in records} == {"success", "fail", "neutral"}
        skill = {"name": "Check ranking", "scope": "research", "applies_to": "Ranking NDCG@10",
                 "procedure": "Inspect ranking metrics after a recipe change.", "evidence": [records[0]["experiment_id"]]}
        merged = dict(skill, procedure="Retain failures when comparing proposals.", evidence=[records[1]["experiment_id"]])
        diagnosed = dict(skill, scope="diagnosis")
        return {"skills": [skill, merged, diagnosed]}

    harness = OfflineHarness(evorec_distill_skills=distill)
    registry = build_registry()
    registry.selected(config)
    with RunStore(tmp_path / "run") as store:
        ctx = initial_context(config, store)
        services = MethodServices(config, store, harness, runner=harness, adapter=FixtureAdapter())
        evolution = EvolutionModule(services, registry)
        orchestrator = ResearchOrchestrator(config, store.run_dir)
        for number in range(1, 11):
            ctx = orchestrator._context(store, f"{number:03d}")
            if number == 6:
                request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
                bundle = RetrieveKnowledgeStep(services, registry).run(request)
                library = load_library(ctx)
                expected = next(skill for skill in library if skill.scope == "research")
                assert [source.source for source in bundle.sources] == [f"evorec:{expected.skill_id}:v1"]
                assert "Retain failures" in bundle.sources[0].excerpt
                assert any(event["kind"] == "evorec_skills_retrieved" for event in store.events())
            result = record_trial(config, store, ctx, score=0.75 if number % 5 == 0 else 0.5,
                                  success=number % 5 != 4)
            receipt = evolution.run(result, ctx)
            if number % 5:
                assert [update.target for update in receipt.updates] == ["context_memory"]
        initial = load_library(orchestrator._context(store, "011"))
        assert len(initial) == 2
        assert {skill.revision for skill in initial} == {2}
        assert all(any(experiment in skill.evidence for experiment in ("exp-005", "exp-004")) for skill in initial)
        assert len(harness.calls) == 2


def test_evorec_invalid_evidence_does_not_publish_a_skill(tmp_path):
    config = fixture_config("evorec", tmp_path)
    config.method_configs["distill_experience.evorec_periodic_skills"]["interval"] = 1
    harness = OfflineHarness(evorec_distill_skills={"skills": [{
        "name": "Unsubstantiated rule", "scope": "research", "applies_to": "Ranking",
        "procedure": "Inspect ranking", "evidence": ["unknown-experiment"],
    }]})
    with RunStore(tmp_path / "run") as store:
        ctx = initial_context(config, store)
        registry = build_registry()
        services = MethodServices(config, store, harness, adapter=FixtureAdapter())
        result = record_trial(config, store, ctx, score=0.75)
        policy = registry.bind_policy(config.search_policy, services)
        policy.settle_trial(ctx, result, 1)
        with pytest.raises(ValueError, match="experiment IDs from the distillation batch"):
            EvolutionModule(services, registry).run(result, ctx)
        assert store.get("champion")["experiment_id"] == result.experiment_id
        assert store.get("capabilities", {}) == {}
        assert policy.should_stop(10) is None
        assert policy.should_stop(11) == "no_improvement"


def test_balancing_retains_available_verdicts():
    batch = balanced_batch([{"verdict": label} for label in ["neutral"] * 8 + ["success", "fail"]], 4)
    assert [row["verdict"] for row in batch] == ["success", "fail", "neutral", "neutral"]


def test_config_rejects_missing_contracts_and_unselected_settings():
    registry = build_registry()
    tbye = load_config(TASK_CONFIGS / "hstu_tbye.yaml")
    tbye.probe_selection = "hypothesis"
    with pytest.raises(ValueError, match="requires source mode and measured implementation reuse"):
        registry.selected(tbye)
    tbye.probe_selection = "implementation"
    tbye.scenario.probe_execution.training_user_limit = 16
    with pytest.raises(ValueError, match="probe-only recipe or training-population overrides"):
        registry.selected(tbye)
    tbye.scenario.probe_execution.training_user_limit = None
    tbye.method_configs["tbye_promotion"]["min_gain"] = -1
    with pytest.raises(ValueError, match="min_gain"):
        registry.selected(tbye)

    evorec = load_config(TASK_CONFIGS / "hstu_evorec.yaml")
    evorec.methods.apply_update = "context_memory"
    with pytest.raises(ValueError, match="Unrecognized or unselected method_configs"):
        registry.selected(evorec)
    del evorec.method_configs["apply_update.evorec_skill_library"]
    with pytest.raises(ValueError, match="need a skill-library updater"):
        registry.selected(evorec)


def test_evorec_skills_can_mix_with_tbye_screening():
    registry = build_registry()
    tbye = load_config(TASK_CONFIGS / "hstu_tbye.yaml")
    tbye.methods.retrieve_knowledge = ["task_diagnostics", "evorec_knowledge"]
    tbye.methods.distill_experience = "evorec_periodic_skills"
    tbye.methods.apply_update = "evorec_skill_library"
    assert len(registry.selected(tbye)) == 13
