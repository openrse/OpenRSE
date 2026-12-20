"""Offline plugin contract tests. Transport and training are simulated, not live Cases."""
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from openrse.config import load_config
from openrse.contracts import (
    AgentTaskResult, ArtifactBundle, DistilledExperience, EvidenceBundle, ExperimentPlan,
    ExperimentResult, KnowledgeBundle, PlanDetails, ProposalSpec, ResearchContext, ScopeSpec,
)
from openrse.evolution.interfaces import UpdateInput
from openrse.evolution.methods.self_evolverec import (
    PairOptions, publish, trace_summary,
)
from openrse.evolution.methods.sers import journal
from openrse.execution.interfaces import AnalysisInput, EvaluationInput
from openrse.execution.methods.evaluation import FixedProtocolEvaluationMethod
from openrse.execution.methods.self_evolverec_metrics import expression_source
from openrse.execution.methods.sers import scores
from openrse.methods import MethodServices, build_registry
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, SelectInput
from openrse.proposal.methods.selection import ProbeScreeningSelector
from openrse.proposal.methods.sers import RewardQuery, query_training_events
from openrse.runtime.llm import InvalidPlanOutput
from openrse.runtime.workspace import file_digest, source_digest
from openrse.store import RunStore

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tasks"
EDIT = dict(proposal_id="p", hypothesis="Compare history evidence", change_object="Change scale",
            expected_impact="Increase ranking accuracy", verification="Check the selected scale")


def assert_settlement_survives_timeout(evolution, result, ctx, monkeypatch):
    """A failed reflection must not undo an already measured promotion."""
    champion = evolution.store.get("champion")
    assert champion["experiment_id"] == result.experiment_id

    def fail_reflection(_request):
        raise TimeoutError("simulated reflection timeout")

    with monkeypatch.context() as patch:
        patch.setattr(evolution.distill_experience, "run", fail_reflection)
        with pytest.raises(TimeoutError, match="simulated reflection"):
            evolution.run(result, ctx)
    assert evolution.store.get("champion") == champion


class Adapter:
    def source_layout(self, scenario):
        return {"protected_paths": ["locked.py"]}

    def editable_files(self, scenario, workspace=None, **kwargs):
        return {"custom.py": workspace / "custom.py"}


class Transport:
    """Both harnesses parse the same structured test responses."""
    ledger = None

    def __init__(self):
        self.research = []
        self.tasks = set()

    def answer(self, task, packet):
        self.tasks.add(task)
        common = "Review the strength of the ranking signal"
        if task == "ser_model_search":
            self.research.append(packet["feedback"])
            return dict(question=common, topics=["ranking"])
        if task == "ser_development":
            assert packet["target_characters"]["verification"] == 400
            assert "locked.py" not in packet["parent_code"]
            assert packet["feedback"] == self.research[-1]
            return dict(hypothesis=common, rationale=common, change=common,
                        edit_file="custom.py", evidence_group="all", verification=common, expected_impact=common,
                        paper=packet["literature"]["papers"][0]["source"])
        if task == "ser_diagnostic_scan":
            return dict(question=common, topics=["ranking"], execution_change=common,
                        diagnostic_gap=common, hunk="h1", alignment="aligned")
        if task == "ser_diagnostic_design":
            signal = "list_similarity" if len(packet["previous_metrics"]) == 3 else "swap_churn"
            return dict(rationale=common, paper=packet["literature"]["papers"][0]["source"],
                        metrics=[dict(name=signal, expression=signal, reduction="mean",
                                      group="all", question=common)])
        if task == "ser_user_reaction":
            return dict(chosen_rank=None, rationale=common, list_critique=common)
        if task == "ser_user_summary":
            return dict(observation=common, recommendation=common, uncertainty=common, cases=["case-1"])
        if task == "ser_diagnosis":
            return dict(explanation=common, sim_consistency="inconclusive",
                        next_question=common, focus=packet["added"][-1])
        if task == "generate_proposals":
            return {"proposals": [EDIT]}
        if task == "plan_reward_analysis":
            return {"question": common, "sql": "SELECT count(*) AS n FROM events"}
        if task == "rank_experiment_journal":
            return dict(selected=packet["eligible"][-1], rationale=common,
                        historical_evidence=["exp-001"] if packet["journal"]["decisions"] else [])
        if task == "analyze_result":
            return dict(summary=common)
        raise AssertionError(task)

    def complete(self, task, payload, response_type):
        return response_type.model_validate(self.answer(task, payload))

    def run(self, request):
        packet = json.loads((request.workspace / "input.json").read_text())
        task = request.goal.split()[1].rstrip(".")
        return AgentTaskResult(task_id=request.task_id, status="success",
                               data={"result": self.answer(task, packet)})


@pytest.fixture(params=["direct_llm", "mini_swe"])
def harness(request):
    return request.param


def setup(tmp_path, slug, harness, monkeypatch):
    registry = build_registry()
    cfg = load_config(CONFIG / ("hstu_" + slug + ".yaml"))
    for key in cfg.harnesses:
        if key.split(".")[1].startswith(slug + "_"):
            cfg.harnesses[key] = harness
    if slug == "self_evolverec":
        cfg.method_configs[slug]["online_retrieval"] = False
    registry.selected(cfg)
    api = Transport()
    store = RunStore(tmp_path)
    services = MethodServices(cfg, store, api, runner=api, adapter=Adapter())

    def invoke(step, name, req):
        spec = registry.resolve(step, slug + "_" + name)
        return registry.bind(spec, services, lambda r: r)(req)

    return registry, services, invoke


def candidate(ctx, name, kind, value):
    root = ctx.run_dir / "rounds" / ctx.round_id
    src = root / "workspace"
    src.mkdir(parents=True)
    (src / "custom.py").write_text("scale = " + str(value))
    ck = root / "artifacts" / "checkpoint.pt"
    ck.parent.mkdir()
    ck.write_text(str(value))
    return ExperimentResult(
        experiment_id=name, round_id=ctx.round_id, kind=kind, status="success", disposition="measured",
        protocol_id=ctx.scenario.protocol_id, checks_passed=True, analysis_status="complete",
        metrics={"ndcg_at_10": value}, code_version=source_digest(src),
        artifacts=ArtifactBundle(workspace=src, files={"checkpoint": ck}, hashes={"checkpoint": file_digest(ck)}))


def update(ctx, result):
    return UpdateInput(ctx, result, EvidenceBundle(result=result), DistilledExperience())


@pytest.mark.parametrize("search", ["self_evolverec_pairs", "greedy"])
@pytest.mark.parametrize("targets", [None, 1, 2], ids=["legacy", "one_plus_support", "two_primary"])
def test_feedback_pair_roundtrip(harness, tmp_path, monkeypatch, search, targets):
    from openrse.evolution.flow import EvolutionModule
    from openrse.evolution.methods.self_evolverec import inherited_diagnostics
    from openrse.orchestrator import ResearchOrchestrator
    registry, s, invoke = setup(tmp_path, "self_evolverec", harness, monkeypatch)
    controller = ResearchOrchestrator(s.config, tmp_path, registry=registry)
    evolution = EvolutionModule(s, registry)
    s.config.search_policy = search
    if targets:
        s.config.method_configs["self_evolverec"]["max_planned_files"] = targets
        files = ["custom.py", "weights.py"]
        monkeypatch.setattr(s.adapter, "editable_files",
                            lambda scenario, workspace, **kw: {k: workspace / k for k in files})
        answer = s.reasoner.answer

        def multi_answer(task, packet):
            reply = answer(task, packet)
            if task == "ser_development":
                reply.pop("edit_file")
                assert packet["max_planned_files"] == targets
                reply.update(edit_files=files[:targets],
                             change="Use the estimated confidence to weight the loss.",
                             rationale="Use the measured " + packet["feedback"]["focus"] + " as evidence.")
            elif task == "ser_diagnostic_scan":
                reply.pop("hunk")
                assert {v["file"] for v in packet["changes"].values()} == set(files)
                reply.update(hunks=list(packet["changes"]),
                             execution_change="Confidence flows from the model into the weighted loss.")
            elif task == "ser_diagnostic_design":
                assert {h["file"] for h in packet["linked_hunks"]} == set(files)
            return reply

        monkeypatch.setattr(s.reasoner, "answer", multi_answer)
    registry.selected(s.config)
    policy = registry.bind_policy(s.config.search_policy, s)
    monkeypatch.setattr(FixedProtocolEvaluationMethod, "__call__", lambda *a: {"ndcg_at_10": 0.3})

    def observe(services, request):
        root = request.artifacts.parent
        raw = dict(rows=[dict(margin=-1, embedding_cosine=0.1, length_band="short",
                              popularity_band="tail", swap_churn=0.3, list_similarity=0.2)],
                   binding=dict(model=source_digest(root / "workspace"),
                                checkpoint=file_digest(request.artifacts / "checkpoint.pt")),
                   sample_sha256="sample", users=[{}], profile="training_only_proxies")
        publish(s.store, root / "self_evolverec" / "observations.json", raw)
        return raw

    monkeypatch.setattr("openrse.execution.methods.self_evolverec.observations", observe)
    for i, score in enumerate([0.3, 0.2, 0.4]):
        ctx = ResearchContext(run_dir=tmp_path, round_id=f"{i:03}", scenario=s.config.scenario)
        name = "baseline" if not i else f"exp-{i:03}"
        if i:
            ctx = controller._context(s.store, ctx.round_id)
            ctx = policy.prepare_round(ctx, i).ctx
            assert ctx.champion.experiment_id == ("baseline" if i == 1 or search == "greedy" else "exp-001")
            scope = ScopeSpec(task_id=ctx.scenario.task_id)
            knowledge = invoke("retrieve_knowledge", "retrieval", KnowledgeInput(ctx, scope))
            batch = invoke("generate_proposals", "proposal", GenerateInput(ctx, scope, knowledge, 1))
            prop = batch.proposals[0]
        else:
            prop = ProposalSpec(**EDIT)
        result = candidate(ctx, name, "formal" if i else "baseline", score)
        src = result.artifacts.workspace
        if targets:
            (src / "custom.py").write_text(f"def confidence(n): return n / (n + {i + 1})\n")
            (src / "weights.py").write_text(
                "from custom import confidence\n"
                f"def weighted_loss(n, loss): return loss * confidence(n) ** {i}\n")
            result.code_version = source_digest(src)
        if not i:
            ctx.scenario.repository = src
        dest = src.parent / "artifacts"
        plan = ExperimentPlan(experiment_id=name, kind=result.kind, round_id=ctx.round_id, proposal=prop,
            parent_id=ctx.champion.experiment_id if i else None, protocol_id=result.protocol_id,
            details=PlanDetails(implementation_task="change scale"))
        s.store.set("execution_plan:" + name, plan.model_dump(mode="json"))
        s.store.set(f"round:{ctx.round_id}:active_plan", name)
        invoke("evaluate", "diagnostic_evaluation", EvaluationInput(ctx, plan, src, dest, src.parent))
        req = AnalysisInput(ctx, plan, result.metrics, dest)
        invoke("analyze_result", "sim", req)
        invoke("analyze_result", "diag", req)
        s.store.set("result:" + name, result.model_dump(mode="json"))
        if not i:
            s.store.set("champion", result.model_dump(mode="json"))
        else:
            policy.settle_trial(ctx, result, i)
            assert s.store.get("champion")["experiment_id"] == ("baseline" if i == 1 else name)
            if i == 2:
                assert_settlement_survives_timeout(evolution, result, ctx, monkeypatch)
            evolution.run(result, ctx)
            evolution.run(result, ctx)  # persisted publication remains idempotent on resume
            cap = s.store.get("capabilities")["self_evolverec.diagnostics." + name]
            assert set(cap["artifacts"]) == {"definitions", "measurements"}
    if search == "greedy":
        assert s.reasoner.research[1]["focus"] == "poor_margin"
        assert not trace_summary(s.store, s.config)["used_evolved_parent"]
    else:
        assert s.reasoner.research[1]["focus"] == "list_similarity"
        assert s.reasoner.research[1]["measured"]["all"]["value"] == 0.2
        assert trace_summary(s.store, s.config)["complete"]
        source = s.reasoner.research[1]["diagnosis_source"]
        diag = json.loads((src.parent / "self_evolverec/diag.json").read_text())
        trace = json.loads((src.parent / "feedback_trace.json").read_text())
        if targets:
            assert trace["planned_files"] == files[:targets]
            assert trace["scanned_files"] == files
            assert {h["file"] for h in trace["changed_hunks"]} == set(files)
            assert "list_similarity" in trace["reason"]
            assert all(name in prop.change_object for name in files[:targets])
        assert source == diag["diagnosis_source"] == trace["diagnosis_source"]
        assert source["target"] == "self_evolverec.diagnostics.exp-001"
        assert "list_similarity" in diag["inherited_metrics"]
        assert trace["cited_measurement"] == s.reasoner.research[1]["measured"]["all"]
        assert "list_similarity[all]=0.2" in prop.verification
        # Missing, misdirected or stale pointers must fail even for a cached analysis.
        target = source["target"]
        pointer = ctx.capabilities[target]
        for replacement in (None, pointer.model_copy(update={"version":"stale"}),
                            pointer.model_copy(update={"artifacts":{"definitions": tmp_path/"wrong"}})):
            caps = {} if replacement is None else {target:replacement}
            bad = ctx.model_copy(update={"capabilities":caps})
            with pytest.raises(ValueError, match="capability"):
                invoke("analyze_result", "diag", AnalysisInput(bad, plan, result.metrics, dest))
        old = controller._context(s.store,"003").model_copy(update={"champion":ctx.champion})
        assert inherited_diagnostics(s.store, old, "exp-001")[-1] == source
        assert "self_evolverec.diagnostics.exp-002" in old.capabilities
    (src.parent / "self_evolverec" / "diagnostics.py").write_text("changed")
    with pytest.raises(ValueError):
        invoke("apply_update", "pair_archive", update(ctx, result))
    assert s.store.get("champion")["experiment_id"] == "exp-002"
    s.store.close()


def training_receipt(dest, ctx, version):
    f = dest / "protocol.json"
    f.parent.mkdir(exist_ok=True, parents=True)
    f.write_text(json.dumps(dict(kind="probe", protocol=ctx.scenario.protocol_id,
                                 evaluation_view="training_inner_holdout", inference_source_sha256=version)))
    return {"files": {"protocol": str(f)}, "hashes": {"protocol": file_digest(f)}}


def test_specialist_screen_roundtrip(harness, tmp_path, monkeypatch):
    registry, s, invoke = setup(tmp_path, "sers", harness, monkeypatch)
    policy = registry.bind_policy(s.config.search_policy, s)
    ctx = ResearchContext(run_dir=tmp_path, round_id="000", scenario=s.config.scenario)
    parent = candidate(ctx, "baseline", "baseline", 0.5)
    ctx.scenario.repository = parent.artifacts.workspace
    s.store.set("result:baseline", parent.model_dump(mode="json"))
    history = tmp_path / "train_sequences"
    history.mkdir()
    for key, arr in dict(offsets=[0, 2], items=[1, 2], timestamps=[0, 1]).items():
        np.save(history / (key + ".npy"), arr)
    monkeypatch.setattr("openrse.proposal.methods.sers.training_view", lambda *a: nullcontext(tmp_path))

    def measure(self, req, index, prop, scored, evidence, measurements):
        if index == 1:
            raise InvalidPlanOutput("malformed")
        pid = f"probe-{req.ctx.round_id}-{index}"
        version = "a" * 64
        scored.append((index, prop.proposal_id, pid, version))
        measurements[pid] = dict(status="success", checks_passed=True, code_version=version,
            proposal_id=prop.proposal_id, metrics=dict(inner_validation_nll=1.2, ndcg_at_10=0.3),
            artifacts=training_receipt(tmp_path / pid, req.ctx, version))

    monkeypatch.setattr(ProbeScreeningSelector, "_measure_one", measure)
    for i in (1, 2):
        ctx = ctx.model_copy(update={"round_id": f"{i:03}", "champion": parent})
        knowledge = KnowledgeBundle()
        batch = invoke("generate_proposals", "specialists",
                       GenerateInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id), knowledge, policy.prepare_round(ctx, i).proposal_count))
        sel = invoke("select_proposal", "journal_ranking", SelectInput(ctx, batch, knowledge))
        assert sel.probe_experiment_id == f"probe-{i:03}-2"
        result = candidate(ctx, f"exp-{i:03}", "formal", 0.4)
        result.code_version = sel.probe_code_version
        plan = ExperimentPlan(experiment_id=result.experiment_id, round_id=ctx.round_id,
            proposal=batch.proposals[2], protocol_id=result.protocol_id,
            details=PlanDetails(implementation_task="change scale"))
        req = AnalysisInput(ctx, plan, result.metrics, result.artifacts.workspace.parent / "artifacts")
        invoke("analyze_result", "screen_analysis", req)
        s.store.set("result:" + result.experiment_id, result.model_dump(mode="json"))
        invoke("apply_update", "journal", update(ctx, result))
    log = journal(s.store, 2)
    assert log["decisions"][-1]["historical_evidence"] == ["exp-001"]
    assert log["candidates"]["001-architecture-1"]["status"] == "planning_failed"
    with pytest.raises(ValueError):
        query_training_events(tmp_path, RewardQuery(question="scope", sql="SELECT * FROM events"))
    s.store.close()


@pytest.mark.parametrize("path", sorted(CONFIG.glob("*.yaml")), ids=lambda p: p.stem)
def test_task_configs(path):
    from openrse.tasks.acceptance import preview_task
    cfg = load_config(path)
    if cfg.acceptance:
        preview_task(cfg)
    else:
        build_registry().selected(cfg)


def test_config_rejections():
    cfg = load_config(CONFIG / "hstu_sers.yaml")
    cfg.method_configs["unused"] = {}
    with pytest.raises(ValueError, match="unselected"):
        build_registry().selected(cfg)
    with pytest.raises(ValidationError):
        PairOptions(model_factory="x:Y", pad_batch="x:pad", simulator_users=4, diagnostic_users=2)
    cfg = load_config(CONFIG / "hstu_self_evolverec.yaml")
    cfg.methods.analyze_result = ["self_evolverec_diag", "self_evolverec_sim"]
    with pytest.raises(ValueError, match="precede"):
        build_registry().selected(cfg)


@pytest.mark.parametrize("expr", ["history_length", "getattr(margin,'x')", "missing_field"])
def test_invalid_metric(expr):
    with pytest.raises(ValueError):
        expression_source(expr)


def test_screen_mask_and_loss():
    top, nll = scores(np.zeros((1, 12)), np.array([2]), [np.array([1])])
    assert top[0, 0] == 2 and nll == pytest.approx(np.log(12))
    with pytest.raises(ValueError):
        scores(np.full((1, 12), float("nan")), np.array([2]), [np.array([1])])

@pytest.mark.parametrize("fault", [None, "old_source", "wrong_replay", "old_checkpoint", "all_fresh_failed", "champion_returns", "failed_formal", "missing_proxy"])
def test_sers_pool_lifecycle(tmp_path, monkeypatch, fault):
    pool_lifecycle(tmp_path, monkeypatch, fault, "ndcg_at_10", "max")


@pytest.mark.parametrize("metric,direction", [("auc", "max"), ("log_loss", "min")])
def test_sers_portable_pool(tmp_path, monkeypatch, metric, direction):
    pool_lifecycle(tmp_path, monkeypatch, None, metric, direction)


def pool_lifecycle(tmp_path, monkeypatch, fault, metric, direction):
    """Real workflow, handoff, source validation and settlement; simulated task and LLM."""
    from dataclasses import replace
    from openrse.contracts import ImplementationResult, ResultAnalysis, TrainingResult
    from openrse.evolution.flow import EvolutionModule
    from openrse.execution.flow import ExecutionModule
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.proposal.flow import ProposalModule
    from openrse.proposal.steps import BuildPlanStep

    registry, services, _ = setup(tmp_path, "sers", "direct_llm", monkeypatch)
    cfg, store = services.config, services.store
    cfg.scenario.metric, cfg.scenario.direction = metric, direction
    if metric != "ndcg_at_10":
        cfg.method_configs["sers_journal_ranking"] = {"optimizer": {"metric": "probe_loss", "direction": "min"},
                                                     "architecture": None}
    registry.selected(cfg)
    cfg.budget.max_rounds = 4
    ctx = ResearchContext(run_dir=tmp_path, round_id="000", scenario=cfg.scenario)
    base = candidate(ctx, "baseline", "baseline", 0.5)
    base.metrics = {metric: 0.5}
    cfg.scenario.repository = base.artifacts.workspace
    store.set("result:baseline", base.model_dump(mode="json"))
    store.set("champion", base.model_dump(mode="json"))
    services.adapter.required_artifacts = lambda: ["checkpoint.pt"]

    def subexperiment(plan, ctx):
        assert policy.allow_subexperiment(plan, ctx)
        return execution.run(plan, ctx)

    services = replace(services, run_experiment=subexperiment)
    execution = ExecutionModule(services, registry)
    workflow = ProposalModule(services, registry)
    policy = registry.bind_policy(cfg.search_policy, services)
    evolution = EvolutionModule(services, registry)
    control = ResearchOrchestrator(cfg, tmp_path, registry=registry)
    workflow.resolve_scope.method = lambda r: ScopeSpec(task_id=cfg.scenario.task_id,
                                                       constraints=cfg.scenario.constraints)
    workflow.retrieve_knowledge.method = lambda r: KnowledgeBundle()
    monkeypatch.setattr(BuildPlanStep, "run", lambda self, req, **kw: PlanDetails(implementation_task="change scale"))
    monkeypatch.setattr("openrse.execution.flow.feasibility", lambda *a, **kw: None)
    execution.repository.method = lambda r: AgentTaskResult(task_id=r.task_id, status="success")
    jobs = []

    def implement(r):
        if r.plan.kind == "probe":
            tag = r.plan.proposal.proposal_id
            if r.plan.experiment_id.endswith("-review"):
                assert "+tag = " + repr(tag) in r.plan.details.implementation_task
                if fault == "wrong_replay":
                    tag += "-other"
            (r.workspace / "custom.py").write_text("tag = " + repr(tag) + "\n")
        return ImplementationResult(checks_passed=True, code_version=source_digest(r.workspace))

    def train(r):
        jobs.append(r.plan.experiment_id)
        if fault == "failed_formal" and r.plan.experiment_id == "exp-002":
            from openrse.execution.interfaces import CandidateFailure
            raise CandidateFailure({"message": "simulated failure before measurement"})
        log = r.workspace.parent / "job.log"
        log.write_text("simulated training")
        (r.artifacts / "checkpoint.pt").write_text(r.plan.proposal.proposal_id)
        return TrainingResult(log=str(log))

    execution.implementation.method = implement
    execution.training.method = train
    def evaluate(r):
        if r.plan.kind == "probe":
            training_receipt(r.artifacts, r.ctx, source_digest(r.workspace))
        score = (0.8 if fault == "champion_returns" and r.plan.experiment_id == "exp-001"
                 else 0.6 if r.plan.experiment_id == "exp-002" else 0.4)
        metrics = {metric: score if direction == "max" else 1 - score}
        if r.plan.kind == "probe" and fault != "missing_proxy":
            metrics["inner_validation_nll" if metric == "ndcg_at_10" else "probe_loss"] = 1.3
        return metrics

    execution.evaluation.method = evaluate
    execution.analysis.method = lambda r: ResultAnalysis(summary="simulated score")
    choices = ["001-reward-1", "001-architecture-1", "001-architecture-1", "001-reward-1"]
    calls = []
    default = services.reasoner.answer

    def answer(task, payload):
        if task != "rank_experiment_journal":
            return default(task, payload)
        selected = choices[len(calls)]
        assert payload["formal_objective"] == {"metric": metric, "direction": direction}
        assert payload["baseline_formal_score"] == 0.5
        if metric != "ndcg_at_10":
            assert "ndcg" not in payload["instructions"].lower()
        calls.append(payload["eligible"])
        return dict(selected=selected, rationale="Compare prior outcomes",
                    historical_evidence=[] if len(calls) == 1 else ["exp-001"])

    services.reasoner.answer = answer

    def run(n):
        rid = f"{n:03d}"
        store.set("sers:query:" + rid, {"rows": [[1]]})
        ctx = control._context(store, rid)
        directive = policy.prepare_round(ctx, n)
        store.put_once(f"round:{rid}:context", ctx.model_dump(mode="json"))
        result = control._research_trial(store, None, workflow, execution, ctx, count=directive.proposal_count)
        if result is None:
            result = policy.on_no_proposal(ctx, n)
        if result is None:
            return
        expected = "failed" if fault == "failed_formal" and n == 2 else "success"
        assert result.status == expected, result.error
        policy.settle_trial(ctx, result, n)
        policy.settle_trial(ctx, result, n)  # safe resume before evolution
        if fault is None and n == 2:
            assert_settlement_survives_timeout(evolution, result, ctx, monkeypatch)
        evolution.run(result, ctx)

    try:
        if fault == "missing_proxy":
            with pytest.raises(ValueError, match="optimizer screening metric"):
                run(1)
            assert not calls and "exp-001" not in jobs
            return
        run(1)
        assert journal(store, 1)["active"] == choices[0]
        if fault == "old_source":
            src = Path(store.get("result:probe-001-1")["artifacts"]["workspace"])
            (src / "custom.py").write_text("changed = True")
            with pytest.raises(ValueError, match="source"):
                run(2)
            assert "exp-002" not in jobs
            return
        if fault == "all_fresh_failed":
            def broken(*args, **kwargs):
                raise InvalidPlanOutput("invalid fresh proposal")
            monkeypatch.setattr(ProbeScreeningSelector, "_measure_one", broken)
        run(2)
        if fault == "failed_formal":
            log = journal(store, 2)
            assert log["active"] == choices[0]
            assert log["decisions"][1]["settlement"]["retired"] == []
            assert store.get("champion")["experiment_id"] == "baseline"
            assert policy.prepare_round(control._context(store, "003"), 3).proposal_count == 8
            return
        if fault == "wrong_replay":
            assert store.get("sers:review:002")["same_candidate_verified"] is False
            assert "exp-002" not in jobs and journal(store, 2)["active"] == choices[0]
            return
        assert store.get("execution_plan:exp-002")["probe_experiment_id"] == "probe-002-review"
        expected = "exp-001" if fault == "champion_returns" else "exp-002"
        assert store.get("champion")["experiment_id"] == expected
        assert journal(store, 2)["active"] == choices[1]
        if fault == "all_fresh_failed":
            assert len(calls[1]) == 3
            return
        if fault == "old_checkpoint":
            path = store.get("result:exp-002")["artifacts"]["files"]["checkpoint"]
            Path(path).write_text("changed")
            with pytest.raises(ValueError, match="artifact"):
                run(3)
            assert "exp-003" not in jobs
            return
        run(3)
        assert "exp-003" not in jobs and store.get("result:exp-003") is None
        assert not journal(store, 3)["decisions"][-1]["settlement"]["new_formal_measurement"]
        run(4)
        log = journal(store, 4)
        formal = log["candidates"][choices[1]]["formal"]
        assert (formal["metric"], formal["direction"]) == (metric, direction)
        assert formal["score"] == pytest.approx(0.6 if direction == "max" else 0.4)
        assert [len(ids) for ids in calls] == [3, 6, 9, 12]
        assert [d["action"] for d in log["decisions"]] == ["promote", "promote", "retain", "reactivate"]
        assert log["decisions"][1]["settlement"]["retired"] == [choices[0]]
        assert log["decisions"][3]["settlement"]["retired"] == [choices[1]]
        if fault == "champion_returns":
            assert "probe-004-review" not in jobs and "exp-004" not in jobs
            assert log["active"] == choices[0] and log["decisions"][3]["reuse_formal"] == "exp-001"
            return
        assert store.get("execution_plan:probe-004-review")["parent_id"] == "exp-002"
        assert len(log["candidates"][choices[0]]["formal_history"]) == 2
        assert store.get("champion")["experiment_id"] == "exp-002"
        assert len(jobs) == len(set(jobs)) == 12 + 2 + 3
    finally:
        store.close()


@pytest.mark.parametrize("direction,expected", [("max", "high"), ("min", "low")])
def test_proxy_order_and_history_guard(direction, expected):
    from types import SimpleNamespace
    from openrse.proposal.methods.sers import RankingOptions, rank_candidates
    objective, proxies = RankingOptions().resolve(SimpleNamespace(metric="custom", direction=direction))
    rows = {k: dict(role="reward", status="success", code_version="abc",
                    proxy=dict(metric="custom", direction=direction, value=v))
            for k, v in [("low", 0.2), ("high", 0.8)]}
    def complete(task, payload, cls):
        return cls(selected=payload["proxy_order_within_role"]["reward"][0],
                   historical_evidence=[], rationale="compare in metric direction")
    def choose(baseline=0.5):
        return rank_candidates(SimpleNamespace(complete=complete), {"candidates": rows},
                               baseline, objective, proxies).selected
    assert choose() == expected
    with pytest.raises(ValueError, match="baseline metric"):
        choose(None)
    rows["low"]["proxy"]["metric"] = "incomparable"
    with pytest.raises(ValueError, match="screening metrics"):
        choose()
    rows["low"]["formal_history"] = [dict(metric="other", direction=direction)]
    with pytest.raises(ValueError, match="formal objectives"):
        choose()


def test_ranking_config_and_receipt(tmp_path):
    from openrse.proposal.methods.sers import check_probe_view
    cfg = load_config(CONFIG / "hstu_sers.yaml")
    opts = cfg.method_configs["sers_journal_ranking"]
    opts["reward"] = {"metric": cfg.scenario.metric, "direction": "min"}
    with pytest.raises(ValueError, match="Conflicting directions"):
        build_registry().selected(cfg)
    opts["reward"] = {"metric": "auc"}
    with pytest.raises(ValidationError):
        build_registry().selected(cfg)
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=cfg.scenario)
    artifact = training_receipt(tmp_path, ctx, "abc")
    with pytest.raises(ValueError, match="training-only"):
        check_probe_view(artifact, cfg.scenario.protocol_id, "changed")
    (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        check_probe_view(artifact, cfg.scenario.protocol_id, "abc")


def test_ranking_uses_evaluator_contract(monkeypatch):
    from openrse.execution import methods
    from openrse.execution.methods.sers import InnerScreen, ScreenOptions
    cfg = load_config(CONFIG / "hstu_sers.yaml")
    cfg.methods.evaluate = "fixed_protocol"
    options = cfg.method_configs.pop("sers_inner_screen")
    with pytest.raises(ValueError, match="training-only"):
        build_registry().selected(cfg)
    # The same evaluator under a third-party method ID is a compatible provider.
    base = methods.register_methods
    def with_plugin(registry):
        base(registry)
        registry.register("evaluate", "other_training_screen", InnerScreen,
                          config_type=ScreenOptions, config_key="sers_inner_screen", capability="program")
    monkeypatch.setattr(methods, "register_methods", with_plugin)
    cfg.methods.evaluate = "other_training_screen"
    cfg.method_configs["sers_inner_screen"] = options
    build_registry().selected(cfg)


def test_editable_changes_and_scan_constraints(tmp_path):
    from types import SimpleNamespace
    from openrse.execution.methods.self_evolverec_design import changed_hunks, scoped_scan

    a, b = tmp_path / "a", tmp_path / "b"
    for i, root in enumerate((a, b)):
        root.mkdir()
        (root / "locked.py").write_text(str(i))
        (root / "custom.py").write_text("start = %d\n# unchanged\nend = %d\n" % (i, i))
    (a / "old.py").write_text("removed\n")
    (b / "settings.yaml").write_text("factor: 2\n")
    adapter = SimpleNamespace(editable_files=lambda _, root: {
        p.name: p for p in root.iterdir() if p.name != "locked.py"})
    hunks = changed_hunks(SimpleNamespace(adapter=adapter), None, a, b)
    assert [h["op"] for h in hunks.values()] == ["replace", "replace", "delete", "insert"]
    assert "locked.py" not in {h["file"] for h in hunks.values()}
    decision = {"edit_files": ["custom.py", "old.py"]}
    _, schema = scoped_scan(decision, hunks, 2)
    base = dict(question="How does the weight change?", topics=["ranking"],
                execution_change="Change scale and loss", diagnostic_gap="Measure changes in margin",
                alignment="aligned")
    assert schema(**base, hunks=list(hunks)).hunks == list(hunks)
    for ids in ([], ["h1", "h4"], ["h1", "h3", "h3"], ["h1", "h3", "fake"]):
        with pytest.raises(ValidationError):
            schema(**base, hunks=ids)
    assert schema(**(base | {"alignment": "unresolved"}), hunks=["h1"]).alignment == "unresolved"
    with pytest.raises(ValueError, match="planned files"):
        scoped_scan({"edit_files": ["custom.py", "unchanged.py"]}, hunks, 2)
    with pytest.raises(ValueError, match="file list"):
        scoped_scan(decision, hunks, 1)
    _, single = scoped_scan({"edit_file": "custom.py"}, hunks, 1)
    assert single(**base, hunk="h1").hunks == ["h1"]
    with pytest.raises(ValidationError):
        single(**base, hunk="h1", hunks=["h2"])


def test_scoped_planning_rejects_invalid_targets(tmp_path, monkeypatch):
    from openrse.proposal.methods.self_evolverec import plan_edit

    _, s, _ = setup(tmp_path, "self_evolverec", "direct_llm", monkeypatch)
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=s.config.scenario)
    ctx.champion = candidate(ctx, "baseline", "baseline", 0.3)
    names = ["x.py", "y.py", "z.py"]
    monkeypatch.setattr("openrse.proposal.methods.self_evolverec.source_text",
                        lambda *args: dict.fromkeys(names, "value = 1"))
    pair = {"focus": "score", "measured": {"all": {"value": 1}}, "evidence": []}
    found = {"papers": [{"source": "reference"}]}
    s.reasoner.research = [pair]
    answer = s.reasoner.answer
    s.config.method_configs["self_evolverec"]["max_planned_files"] = 2
    for files in ([], names, ["x.py", "x.py"], ["locked.py"], ["../x.py"]):
        def bad(task, packet):
            reply = answer(task, packet)
            reply.pop("edit_file")
            return dict(reply, edit_files=files)
        monkeypatch.setattr(s.reasoner, "answer", bad)
        with pytest.raises(ValidationError):
            plan_edit(s, ctx, [], pair, found)
    for bad_limit in (0, -1, True, 1.5):
        with pytest.raises(ValidationError):
            PairOptions(model_factory="x:Y", pad_batch="x:pad", max_planned_files=bad_limit)
    s.store.close()


def test_development_verification_boundary():
    from pydantic import ValidationError
    from openrse.proposal.methods.self_evolverec import Development

    payload = dict(hypothesis="Test a matched control", rationale="Follow measured evidence",
                   change="Reweight the training objective", edit_files=["custom.py"],
                   verification="证" * 600, expected_impact="Better ranking")
    assert len(Development.model_validate(payload).verification) == 600
    with pytest.raises(ValidationError) as error:
        Development.model_validate({**payload, "verification": "证" * 601})
    assert error.value.errors()[0]["loc"] == ("verification",)
    assert error.value.errors()[0]["type"] == "string_too_long"


@pytest.mark.parametrize("role,domain", [("architecture", "model"), ("optimizer", "training"),
                                          ("reward", "training")])
def test_specialist_planning(harness, role, domain, tmp_path, monkeypatch):
    from openrse.proposal.interfaces import PlanInput
    _, services, invoke = setup(tmp_path, "sers", harness, monkeypatch)
    ctx = ResearchContext(run_dir=tmp_path, round_id="002", scenario=services.config.scenario)
    ctx.champion = candidate(ctx, "baseline", "baseline", 0.5)
    scope = ScopeSpec(task_id=ctx.scenario.task_id)
    p = ProposalSpec(**{**EDIT, "proposal_id": "001-" + role + "-1",
                        "change_object": "[" + role + "] Change scale"})
    # Exercise the real builder and harness with a minimal typed reply.
    def answer(task, packet):
        assert task == "build_plan"
        assert packet["planning_domain"] == domain
        assert packet["method_requirements"]["method"] == domain + "_plan"
        return {"implementation_task": "Change the selected scale", "observations": [
            dict(name=k, kind=k, question="Does scaling work?", criterion="Check runtime scale",
                 capability="cpu_" + k, inputs=["candidate_source", "parent_source", "synthetic_inputs"],
                 comparison="change", parent_behavior="Scale 1", candidate_behavior="Scale 2")
            for k in ("intent", "mechanism")
        ]}
    monkeypatch.setattr(services.reasoner, "answer", answer)
    try:
        for kind in ("probe", "formal"):
            invoke("build_plan", "specialist_plan", PlanInput(ctx, p, scope, kind=kind))
            assert services.store.get(f"sers:planner:002:{kind}:{p.proposal_id}")["planner"] == domain + "_plan"
            assert services.config.methods.build_plan == "sers_specialist_plan"
    finally:
        services.store.close()


@pytest.mark.parametrize("marker", ["", "[feature]", "[optimizer]", "architecture]"])
def test_specialist_plan_rejects_invalid_tag(marker, tmp_path, monkeypatch):
    from openrse.proposal.interfaces import PlanInput
    from openrse.proposal.methods.sers import SpecialistPlan
    _, s, _ = setup(tmp_path, "sers", "direct_llm", monkeypatch)
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=s.config.scenario)
    p = ProposalSpec(**{**EDIT, "proposal_id": "001-architecture-1", "change_object": marker + " edit"})
    try:
        with pytest.raises(ValueError, match="tag"):
            SpecialistPlan(s)(PlanInput(ctx, p, ScopeSpec(task_id=ctx.scenario.task_id)))
        assert not s.reasoner.tasks
    finally:
        s.store.close()
