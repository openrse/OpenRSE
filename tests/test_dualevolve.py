import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from openrse.config import load_config
from openrse.contracts import (
    ArtifactBundle, CapabilityUpdate, DistilledExperience, EvidenceBundle, ExperimentPlan, ExperimentResult,
    PlanDetails, ProposalSpec, ResearchContext, ResearchFeedback,
)
from openrse.evolution.methods.dualevolve_policy import DualEvolveSearchPolicy, promotion_gate
from openrse.evolution.flow import EvolutionModule
from openrse.evolution.interfaces import UpdateInput
from openrse.evolution.methods.dualevolve import delayed_credit, posterior
from openrse.evolution.methods.updates import ResearchToolsUpdater
from openrse.methods import MethodServices, build_registry
from openrse.store import RunStore


CONFIG = Path(__file__).resolve().parents[1] / "configs/tasks/hstu_dualevolve.yaml"


class ProcessReasoner:
    def complete(self, task, payload, response_type):
        if task == "dualevolve_grade":
            hits = []
            for subject, refs in payload["subjects"].items():
                if refs:
                    criterion = next(iter(payload["criteria"]))
                    hits.extend([
                        {"subject": subject, "criterion": criterion, "evidence": refs[:1]},
                        {"subject": subject, "criterion": "invented", "evidence": refs[:1]},
                        {"subject": subject, "criterion": criterion, "evidence": ["missing-reference"]},
                    ])
            return response_type(hits=hits)
        if task == "dualevolve_menu":
            return response_type(harness={
                "operation": "add", "text": "Retain a matched short-budget control before advancing a candidate.",
                "evidence": ["round:1"],
            })
        raise AssertionError(task)


class DualEvolveTest(TestCase):
    def test_promotion_gate_rejects_ties_and_requires_more_gain_from_slower_models(self):
        self.assertFalse(promotion_gate(0.001, 1, 1, 0.001, 0.5)["promote"])
        self.assertTrue(promotion_gate(0.0014, 0.8, 1, 0.001, 0.5)["promote"])
        slow = promotion_gate(0.0014, 2, 1, 0.001, 0.5)
        self.assertFalse(slow["promote"])
        self.assertAlmostEqual(slow["threshold"], 0.0015)

    def test_next_round_credits_previous_action_and_penalizes_missing_measurements(self):
        state = {"ema": 0.3, "pending": "SKILL", "utilities": {"SKILL": []}}
        outcome = delayed_credit(state, 0.6, 5, 6)
        self.assertAlmostEqual(outcome["utility"], 0.3)
        self.assertAlmostEqual(state["ema"], 0.39)
        self.assertAlmostEqual(posterior(state["utilities"]["SKILL"])[0], 0.15)
        penalty = delayed_credit(state, 1.0, 1, 4)
        self.assertAlmostEqual(penalty["utility"], -0.375)
        self.assertAlmostEqual(state["ema"], 0.39)

    def test_lineage_advances_without_promoting_and_backtracks_on_low_rung_stagnation(self):
        config = load_config(CONFIG)
        config.method_configs["dualevolve"]["beam_widths"] = [2, 2, 1]
        with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
            make = lambda exp, rd, score, kind: self.make_result(config, store, exp, rd, score, kind)
            baseline = make("baseline", "000", 0.2, "baseline")
            store.set("champion", baseline.model_dump(mode="json"))
            policy = DualEvolveSearchPolicy(MethodServices(config, store, ProcessReasoner()))
            ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario, champion=baseline)
            first = policy.prepare_round(ctx, 1).ctx
            make("probe-001-0", "001", 0.21, "probe")
            high = make("exp-001", "001", 0.205, "formal")
            store.set("step:001:select_proposal", {"output": {"probe_experiment_id": "probe-001-0"}})
            policy.settle_trial(first, high, 1)
            self.assertEqual(store.get("champion")["experiment_id"], "baseline")

            second = policy.prepare_round(ctx.model_copy(update={"round_id": "002"}), 2).ctx
            self.assertEqual(second.champion.experiment_id, "exp-001")
            make("probe-002-0", "002", 0.20, "probe")
            worse = make("exp-002", "002", 0.201, "formal")
            store.set("step:002:select_proposal", {"output": {"probe_experiment_id": "probe-002-0"}})
            policy.settle_trial(second, worse, 2)

            third = policy.prepare_round(ctx.model_copy(update={"round_id": "003"}), 3).ctx
            self.assertEqual(third.champion.experiment_id, "exp-001")
            self.assertTrue(any("stalled" in rule for rule in third.scenario.constraints))
            final = make("exp-003", "003", 0.199, "formal")
            with patch("openrse.evolution.methods.dualevolve_policy._training_cost", return_value=1.0):
                policy.settle_trial(third, final, 3)
            decision = store.get("dualevolve:promotion:1")
            self.assertEqual(decision["winner"], "exp-001")
            self.assertTrue(decision["promote"])
            self.assertEqual(store.get("champion")["experiment_id"], "exp-001")

    def test_registered_updater_uses_process_evidence_and_exports_rules_to_next_round(self):
        config = load_config(CONFIG)
        config.method_configs["dualevolve"]["beam_widths"] = [1]
        config.method_configs["dualevolve"]["grading_repetitions"] = 1
        config.method_configs["dualevolve"]["stop_after_nonpromoting"] = None
        config.budget.max_rounds = 2
        config.methods.distill_experience = "facts_only"
        config.harnesses.pop("distill_experience.reflective_summary")
        registry = build_registry()
        registry.selected(config)

        with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
            baseline = self.make_result(config, store, "baseline", "000", 0.2, "baseline")
            services = MethodServices(config, store, ProcessReasoner())
            module = EvolutionModule(services, registry)
            ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario, champion=baseline)
            for number in (1, 2):
                rd = f"{number:03d}"
                trial_id = f"exp-{rd}"
                candidate = self.make_result(config, store, trial_id, rd, 0.19, "formal")
                plan = ExperimentPlan(experiment_id=trial_id, round_id=rd, parent_id="baseline",
                    protocol_id=config.scenario.protocol_id,
                    proposal=ProposalSpec(proposal_id=trial_id, change_object="sampling", hypothesis="Test sampling.",
                    verification="Compare matched evaluations.", expected_impact="Different score."),
                    details=PlanDetails(implementation_task="Test the source change."))
                store.set(f"execution_plan:{trial_id}", plan.model_dump(mode="json"))
                store.set(f"dualevolve:promotion:{number}", {"group": number, "start": number,
                    "end": number, "promote": False, "nonpromoting": number, "trials": [{"parent": "baseline"}]})
                module.run(candidate, ctx)
                report = store.get("dualevolve:outer")
                self.assertGreater(report["reward"], 0)
                self.assertEqual(report["dimensions"]["decision"], 1 / 5)
                if number == 1:
                    self.assertEqual(report["pending"], "HARNESS")
                    self.assertIsNone(report["credit"]["utility"])
                    capabilities = {key: CapabilityUpdate.model_validate(value)
                                    for key, value in store.get("capabilities").items()}
                    ctx = ctx.model_copy(update={"round_id": "002", "memory_version": store.get("memory_version"),
                                                 "capabilities": capabilities})
                    directive = DualEvolveSearchPolicy(services).prepare_round(ctx, 2)
                    self.assertTrue(any("Retain a matched short-budget control" in rule
                                        for rule in directive.ctx.scenario.constraints))
                    rule_id = next(rule["id"] for rule in report["rules"] if rule["origin"] == "menu")
                    self.assertIn(rule_id, store.get("dualevolve:rule_use:002")["rule_ids"])
                else:
                    self.assertEqual(report["credit"]["action"], "HARNESS")
                    self.assertAlmostEqual(report["credit"]["utility"], 0.0)

    def test_settled_champion_survives_failed_reflection(self):
        config = load_config(CONFIG)
        config.method_configs["dualevolve"]["beam_widths"] = [1]
        registry = build_registry()

        class FailedReflection:
            def complete(self, task, payload, response_type):
                raise RuntimeError("reflection provider failed")

        with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
            services = MethodServices(config, store, FailedReflection())
            baseline = self.make_result(config, store, "baseline", "000", 0.2, "baseline")
            candidate = self.make_result(config, store, "exp-001", "001", 0.21, "formal")
            store.set("champion", baseline.model_dump(mode="json"))
            ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario, champion=baseline)
            policy = DualEvolveSearchPolicy(services)
            ctx = policy.prepare_round(ctx, 1).ctx
            with patch("openrse.evolution.methods.dualevolve_policy._training_cost", return_value=1.0):
                policy.settle_trial(ctx, candidate, 1)
            with self.assertRaisesRegex(RuntimeError, "reflection provider failed"):
                EvolutionModule(services, registry).run(candidate, ctx)
            self.assertEqual(store.get("champion")["experiment_id"], candidate.experiment_id)
            self.assertTrue(store.get("dualevolve:promotion:1")["promote"])
            self.assertIsNone(store.get("dualevolve:outer"))

    def test_existing_research_tools_do_not_assign_delayed_process_credit(self):
        config = load_config(CONFIG)
        with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
            baseline = self.make_result(config, store, "baseline", "000", 0.2, "baseline")
            result = self.make_result(config, store, "exp-001", "001", 0.19, "formal")
            ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario, champion=baseline)
            plan = ExperimentPlan(experiment_id=result.experiment_id, parent_id=baseline.experiment_id,
                round_id=ctx.round_id, protocol_id=config.scenario.protocol_id,
                proposal=ProposalSpec(proposal_id="sampling", change_object="sampling",
                hypothesis="Test different sampling.", expected_impact="Different score.",
                verification="Compare with the same population."), details=PlanDetails(implementation_task="Edit sampler."))
            store.set("execution_plan:exp-001", plan.model_dump(mode="json"))
            old = ResearchToolsUpdater(MethodServices(config, store, ProcessReasoner()))
            reports = []
            for score in (0.1, 0.9):
                evidence = EvidenceBundle(result=result, process=[ResearchFeedback(
                    kind="process", summary="Controlled process feedback.", evidence=["result:exp-001"],
                    values={"process_reward": score})])
                receipt = old(UpdateInput(ctx, result, evidence, DistilledExperience()))
                reports.append(json.loads(receipt.updates[0].artifacts["report"].read_bytes()))
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(reports[0]["rules"][0]["kind"], "deprioritize")
            self.assertNotIn("credit", reports[0])

    @staticmethod
    def make_result(config, store, experiment, rd, score, kind):
        workspace = store.run_dir / experiment
        workspace.mkdir()
        (workspace / "model.py").write_text("pass\n", encoding="utf-8")
        result = ExperimentResult(experiment_id=experiment, round_id=rd, kind=kind, status="success",
            checks_passed=True, disposition="measured", protocol_id=config.scenario.protocol_id,
            metrics={config.scenario.metric: score}, artifacts=ArtifactBundle(workspace=workspace), code_version=experiment)
        store.set(f"result:{experiment}", result.model_dump(mode="json"))
        return result
