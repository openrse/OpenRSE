import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from openrse.config import load_config
from openrse.contracts import ArtifactBundle, ExperimentPlan, ExperimentResult, PlanDetails, ProposalSpec, ScopeSpec
from openrse.evolution.flow import EvolutionModule
from openrse.methods import MethodServices, build_registry
from openrse.orchestrator import ResearchOrchestrator
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput
from openrse.proposal.steps import GenerateProposalsStep, RetrieveKnowledgeStep
from openrse.store import RunStore


class RecordingReasoner:
    def __init__(self):
        self.requests = {}

    def complete(self, task, payload, response_type):
        self.requests[task] = payload
        if task == "distill_experience":
            return response_type(
                interpretation="Focal weighting underperformed the pairwise objective in this comparison.",
                next_question="Does scoring geometry complement the pairwise objective?",
                suggested_change="Keep the pairwise objective and try cosine scoring.",
                expected_observation="A larger validation NDCG under the fixed protocol.",
            )
        if task == "generate_proposals":
            return response_type(proposals=[{
                "proposal_id": "cosine-scoring",
                "hypothesis": "Cosine scoring may complement the pairwise objective.",
                "change_object": "scoring",
                "expected_impact": "Higher validation NDCG",
                "verification": "Compare against the pairwise reference.",
            }])
        raise AssertionError(f"Unexpected reasoning task: {task}")


class MechanismFeedbackTest(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run_dir = Path(self.directory.name)
        root = Path(__file__).resolve().parents[1]
        self.config = load_config(root / "configs/tasks/hstu_recrsi.yaml")
        # Exercise the first delivery of mechanism feedback independently of Research Line.
        self.config.methods.retrieve_knowledge = ["historical_experience"]
        self.config.methods.generate_proposals = "evidence_reasoning"
        self.config.methods.select_proposal = "default"
        self.config.methods.build_plan = "model_plan"
        self.config.harnesses = {
            "generate_proposals.evidence_reasoning": "direct_llm",
            "distill_experience.mechanism_feedback": "direct_llm",
        }
        self.store = RunStore(self.run_dir)
        self.addCleanup(self.store.close)
        self.reasoner = RecordingReasoner()
        self.registry = build_registry()
        self.services = MethodServices(config=self.config, store=self.store, reasoner=self.reasoner)
        self.orchestrator = ResearchOrchestrator(self.config, self.run_dir, registry=self.registry)
        self.reference = self.experiment("exp-002", "002", 0.3705)
        self.record_result(self.reference)

    def experiment(self, experiment_id, round_id, score):
        workspace = self.run_dir / "rounds" / round_id / "workspace"
        if score is not None:
            workspace.mkdir(parents=True)
            (workspace / "model.py").write_text("pass\n", encoding="utf-8")
        return ExperimentResult(
            experiment_id=experiment_id, round_id=round_id, kind="formal",
            status="success" if score is not None else "failed",
            checks_passed=score is not None,
            protocol_id=self.config.scenario.protocol_id,
            metrics={self.config.scenario.metric: score} if score is not None else {},
            artifacts=ArtifactBundle(workspace=workspace),
            disposition="measured" if score is not None else "infeasible",
        )

    def record_result(self, result):
        row = result.model_dump(mode="json")
        self.store.put_once(f"result:{result.experiment_id}", row)
        return self.store.update_champion(
            row, self.config.scenario.direction, self.config.scenario.metric, result.protocol_id,
        )

    def evolve(self, candidate):
        ctx = self.orchestrator._context(self.store, candidate.round_id)
        plan = ExperimentPlan(
            experiment_id=candidate.experiment_id,
            round_id=candidate.round_id,
            parent_id=self.reference.experiment_id,
            protocol_id=candidate.protocol_id,
            proposal=ProposalSpec(
                proposal_id="focal", hypothesis="Hard-example emphasis explains the pairwise gain.",
                change_object="objective", expected_impact="Match the pairwise design's NDCG.",
                verification="Compare validation NDCG under the same protocol.",
            ),
            details=PlanDetails(implementation_task="Replace the pairwise term with focal-weighted BCE."),
        )
        self.store.put_once(f"execution_plan:{plan.experiment_id}", plan.model_dump(mode="json"))
        self.orchestrator._record_trial(self.store, ctx, plan, candidate)
        self.assertFalse(self.record_result(candidate))
        evolution = EvolutionModule(self.services, self.registry)
        update = evolution.run(candidate, ctx)
        self.assertEqual(evolution.run(candidate, ctx), update)
        return self.orchestrator._context(self.store, "004")

    def test_regression_informs_next_proposal_without_replacing_reference(self):
        # Replays the paper's round-3 pattern using HSTU's OpenRSE metric interface.
        ctx = self.evolve(self.experiment("exp-003", "003", 0.3438))
        self.assertEqual(ctx.champion.experiment_id, "exp-002")
        self.assertEqual(len(ctx.memories), 1)
        record = json.loads(ctx.memories[0].fact)
        self.assertEqual(record["reference_experiment_id"], "exp-002")
        self.assertEqual(record["experiment_id"], "exp-003")
        self.assertAlmostEqual(record["metric_delta"], -0.0267)
        follow_up = json.loads(ctx.memories[0].recommendation)
        self.assertEqual(follow_up["reference_experiment_id"], "exp-002")
        self.assertEqual(follow_up["evidence_experiment_id"], "exp-003")

        scope = ScopeSpec(task_id=ctx.scenario.task_id)
        knowledge = RetrieveKnowledgeStep(self.services, self.registry).run(KnowledgeInput(ctx, scope))
        GenerateProposalsStep(self.services, self.registry).run(GenerateInput(ctx, scope, knowledge, 1))
        proposal_input = self.reasoner.requests["generate_proposals"]
        self.assertEqual(proposal_input["champion"]["experiment_id"], "exp-002")
        self.assertEqual(proposal_input["knowledge"]["memories"][0]["source_experiment"], "exp-003")
        self.assertEqual(json.loads(proposal_input["knowledge"]["memories"][0]["recommendation"]), follow_up)

    def test_unmeasured_failure_is_recorded_without_candidate_source(self):
        ctx = self.evolve(self.experiment("exp-003", "003", None))
        record = json.loads(ctx.memories[0].fact)
        self.assertEqual(record["execution_status"], "failed")
        self.assertIsNone(record["candidate_score"])
        self.assertIsNone(record["metric_delta"])
        self.assertNotIn("distill_experience", self.reasoner.requests)
