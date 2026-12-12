from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pydantic import ValidationError

from openrse.config import load_config
from openrse.contracts import ArtifactBundle, ExecutionSpec, ExperimentResult, ResearchContext
from openrse.evolution.flow import EvolutionModule
from openrse.methods import MethodServices, build_registry
from openrse.proposal.flow import ProposalModule
from openrse.proposal.methods.mechanism_space import (
    CatalogDraft, CatalogReview, MechanismProgram, Primitive, assemble_catalog, resolve_program, source_evidence,
)
from openrse.proposal.methods.research_line import ROLE_INSTRUCTIONS, selected_mechanism
from openrse.execution.methods.recrsi import validate_mechanism_implementation
from openrse.tasks import get_adapter
from openrse.store import RunStore


def primitive(key, axis, symbol, path="model.py", **extras):
    return Primitive(
        primitive_id=key, axis=axis, anchors=[{"path": path, "symbol": symbol}],
        operation=f"Modify {key}.", effect_path="The altered computation reaches the logits.",
        implementation_requirements=["Keep existing interfaces."], **extras,
    )


def program(*ids):
    return {"mode": "SELECT" if len(ids) == 1 else "COMPOSE",
            "interventions": [{"primitive_id": value} for value in ids]}


class MechSpaceTest(TestCase):
    def test_assembler_enforces_review_anchors_and_composition(self):
        primitives = [
            primitive("normalization", "representation", "encode", parameters={"scale": [2]}),
            primitive("learned_head", "scoring", "score"),
            primitive("residual", "architecture", "block"),
            primitive("centering", "representation", "encode"),
            primitive("protected", "scoring", "evaluate", "evaluate.py"),
            primitive("duplicate", "scoring", "score"),
            primitive("duplicate", "objective", "score"),
            primitive("rejected", "sampling", "score"),
        ]
        review = CatalogReview(
            accepted_ids=[item.primitive_id for item in primitives if item.primitive_id != "rejected"],
            rejected=[{"primitive_id": "rejected", "reason": "Inert."}],
            incompatible_pairs=[{"left": "residual", "right": "learned_head", "reason": "Incompatible."}],
        )
        space = assemble_catalog(CatalogDraft(primitives=primitives), review,
                                 {"model.py:encode", "model.py:score", "model.py:block"}, "source")
        self.assertEqual(set(space.primitives), {"normalization", "learned_head", "residual", "centering"})
        self.assertEqual(space.rejected["rejected"], "Inert.")
        valid = MechanismProgram.model_validate({
            "mode": "COMPOSE", "interventions": [
                {"primitive_id": "normalization", "parameters": {"scale": 2}}, {"primitive_id": "learned_head"},
            ],
        })
        self.assertEqual([item.primitive_id for item in resolve_program(space, valid)], ["normalization", "learned_head"])
        equally_numeric = valid.model_copy(deep=True)
        equally_numeric.interventions[0].parameters["scale"] = 2.0
        with self.assertRaisesRegex(ValueError, "allowed values"):
            resolve_program(space, equally_numeric)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            resolve_program(space, MechanismProgram.model_validate(program("learned_head", "residual")))
        with self.assertRaisesRegex(ValueError, "distinct intervention axes"):
            resolve_program(space, MechanismProgram.model_validate(program("centering", "normalization")))
        no_conflicts = space.model_copy(update={"incompatible_pairs": []})
        with self.assertRaisesRegex(ValueError, "limit of 2"):
            resolve_program(no_conflicts, MechanismProgram.model_validate(program("centering", "learned_head", "residual")))
        with self.assertRaisesRegex(ValueError, "unknown"):
            resolve_program(space, MechanismProgram.model_validate(program("invented")))


class ProposalReasoner:
    def __init__(self):
        self.calls = []
        self.plan_response = None

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        primitives = [
            primitive("norm", "representation", "encode"),
            primitive("temperature", "scoring", "score"),
            primitive("residual", "architecture", "block"),
        ]
        if task == "mech_space_generate":
            return response_type(primitives=primitives)
        if task == "mech_space_review":
            return response_type(accepted_ids=[item.primitive_id for item in primitives])
        if task == "research_line":
            chosen = {
                "mechanism_composer": ["norm", "temperature"],
                "lineage_refiner": ["temperature"],
                # Same interventions in reverse order must be deduplicated.
                "falsification_designer": ["temperature", "norm"],
                "frontier_architect": ["residual"],
            }[payload["role"]]
            return response_type(hypothesis={
                "program": program(*chosen), "hypothesis": "Change the latent score distribution.",
                "rationale": "Inspect score variation relative to the reference.",
                "observable_prediction": "Item-level score variation changes.",
                "verification": "Compare scores on identical synthetic inputs.",
            })
        if task == "distill_experience":
            return response_type(
                interpretation="The measured candidate fell below its reference.",
                next_question="Which selected mechanism contributed to the loss?",
                suggested_change="Run an isolated scoring change with matched controls.",
                expected_observation="The isolated score effect distinguishes the two axes.",
            )
        if task == "build_plan":
            self.plan_response = response_type
            return response_type(implementation_task="Edit the selected computation.", observations=[
                {"name": k, "kind": k, "capability": "cpu_" + k, "comparison": "invariance" if k == "intent" else "change",
                 "inputs": ["synthetic_inputs", "parent_source", "candidate_source"],
                 "question": "How does the score change?", "criterion": "Synthetic score changes.",
                 **({"parent_behavior": "Original score", "candidate_behavior": "Adjusted score"}
                    if k == "mechanism" else {})}
                for k in ("intent", "mechanism")
            ])
        raise AssertionError(task)


class ResearchLineTest(TestCase):
    def test_pipeline_binds_roles_reference_plan_and_real_source_anchors(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs/tasks/hstu_recrsi.yaml")
        config.methods.retrieve_knowledge = ["mech_space", "historical_experience"]
        config.harnesses.pop("retrieve_knowledge.task_diagnostics")
        registry = build_registry()
        registry.selected(config)

        with TemporaryDirectory() as temp, RunStore(Path(temp) / "run") as store:
            source = Path(temp) / "reference"
            source.mkdir()
            model = "def encode(x): return x\ndef score(x): return x\ndef block(x): return x\n"
            (source / "model.py").write_text(model, encoding="utf-8")
            (source / "evaluate.py").write_text("def fixed(x): return x\n", encoding="utf-8")
            config.scenario.repository = source
            adapter = get_adapter(config.scenario.adapter)
            self.assertEqual(set(source_evidence(adapter, config.scenario)),
                             {"model.py:encode", "model.py:score", "model.py:block"})
            reference = ExperimentResult(experiment_id="baseline", round_id="000", status="success",
                protocol_id=config.scenario.protocol_id, checks_passed=True, kind="baseline",
                metrics={config.scenario.metric: 0.2}, artifacts=ArtifactBundle(workspace=source), code_version="source")
            reasoner = ProposalReasoner()
            services = MethodServices(config, store, reasoner, adapter=adapter)
            module = ProposalModule(services, registry)
            ctx = ResearchContext(round_id="001", run_dir=store.run_dir, scenario=config.scenario, champion=reference)
            first = module.run(ctx)
            self.assertEqual(module.run(ctx), first)
            store.handoff_plan("001", first.experiment_id, first.model_dump(mode="json"))
            candidate = selected_mechanism(store, first)
            self.assertEqual(candidate.role, "mechanism_composer")
            self.assertEqual(first.parent_id, "baseline")
            self.assertEqual(first.details.execution, ExecutionSpec(initialization="fresh"))
            self.assertIn(candidate.proposal_id, first.details.implementation_task)
            self.assertEqual({step.kind for step in first.details.observations}, {"intent", "mechanism"})
            attempted_override = first.details.model_dump()
            attempted_override["execution"]["parameters"] = {"lr": 0.03}
            with self.assertRaisesRegex(ValidationError, "Leave changes and execution overrides empty"):
                reasoner.plan_response.model_validate(attempted_override)
            roles = [payload for task, payload in reasoner.calls if task == "research_line"]
            self.assertEqual([payload["role"] for payload in roles], list(ROLE_INSTRUCTIONS))
            self.assertEqual([peer["role"] for peer in roles[-1]["peers"]], ["mechanism_composer", "lineage_refiner"])
            pool = store.get("recrsi:pool:001")
            self.assertIn("Duplicate", pool["rejected"]["falsification_designer"])
            proposals = store.get("step:001:generate_proposals")["output"]["proposals"]
            self.assertEqual(len(proposals), config.proposal_count)
            self.assertIn("recrsi-abstain-falsification_designer", {p["proposal_id"] for p in proposals})

            second = module.run(ctx.model_copy(update={"round_id": "002"}))
            self.assertEqual(selected_mechanism(store, second).role, "lineage_refiner")
            self.assertEqual(sum(task == "mech_space_generate" for task, _ in reasoner.calls), 1)
            self.assertEqual(sum(task == "mech_space_review" for task, _ in reasoner.calls), 1)

            workspace = Path(temp) / "candidate"
            workspace.mkdir()
            (workspace / "evaluate.py").write_bytes((source / "evaluate.py").read_bytes())
            (workspace / "model.py").write_text(model.replace("encode(x): return x", "encode(x): return x * 2"),
                                               encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model.py:score"):
                validate_mechanism_implementation(candidate, source, workspace, adapter, config.scenario)
            (workspace / "model.py").write_text(model.replace("return x", "return x * 2"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside its program: model.py:block"):
                validate_mechanism_implementation(candidate, source, workspace, adapter, config.scenario)
            (workspace / "model.py").write_text(model.replace("return x", "return x * 2", 2)
                                               + "def new_helper(x): return x + 1\n", encoding="utf-8")
            validate_mechanism_implementation(candidate, source, workspace, adapter, config.scenario)
            (workspace / "other.py").write_text("pass\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside its recorded program"):
                validate_mechanism_implementation(candidate, source, workspace, adapter, config.scenario)

            measured = ExperimentResult(
                experiment_id=first.experiment_id, round_id=first.round_id, protocol_id=first.protocol_id,
                status="success", kind="formal", checks_passed=True, metrics={ctx.scenario.metric: 0.18},
                artifacts=ArtifactBundle(workspace=workspace), disposition="measured",
            )
            store.set("champion", reference.model_dump(mode="json"))
            EvolutionModule(services, registry).run(measured, ctx)
            payload = next(packet for task, packet in reasoner.calls if task == "distill_experience")
            feedback = payload["mechanism_record"]
            self.assertEqual(feedback["research_role"], "mechanism_composer")
            self.assertEqual(feedback["mechanism_program"], candidate.hypothesis.program.model_dump(mode="json"))
            self.assertAlmostEqual(feedback["metric_delta"], -0.02)
            self.assertEqual(payload["next_reference_experiment_id"], "baseline")
