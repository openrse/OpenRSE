"""The opt-in paper methods use the standard registry and typed harnesses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from openrse.config import load_config
from openrse.contracts import AgentTaskResult, PlanDetails, ResearchContext, ScopeSpec
from openrse.evolution.methods.distillation import MechanismFollowUp
from openrse.evolution.methods.dualevolve import EditMenu
from openrse.execution.interfaces import CheckProgram
from openrse.methods import MethodServices, build_registry
from openrse.proposal.interfaces import KnowledgeInput
from openrse.proposal.methods.mechanism_space import CatalogReview, MechSpaceProvider
from openrse.proposal.methods.research_line import RoleResponse
from openrse.store import RunStore


ROOT = Path(__file__).resolve().parents[1] / "configs/tasks"


class PaperMethodRegistryTests(TestCase):
    def test_registered_reasoners_resolve_both_harnesses_and_parse_typed_results(self):
        class StructuredResponse:
            def complete(self, task, payload, response_type):
                return response_type.model_validate(payload["response"])

        class EvidenceRunner:
            def run(self, task):
                packet = json.loads((task.workspace / "input.json").read_text(encoding="utf-8"))
                return AgentTaskResult(task_id=task.task_id, status="success",
                                       data={"result": packet["response"]})

        registry = build_registry()
        plan = {"implementation_task": "Keep the fixed evaluation plan."}
        for paper, leaves in {
            "recrsi": [
                ("retrieve_knowledge", "mech_space", CatalogReview, {"accepted_ids": ["test"]}),
                ("generate_proposals", "research_line", RoleResponse, {"hypothesis": None, "abstention_reason": "Infeasible."}),
                ("build_plan", "mechanism_plan", PlanDetails, plan),
                ("implement_and_check", "recrsi_implementation", CheckProgram,
                 {"python_source": "def check(packet): return {'passed': True}", "rationale": "Check the frozen behavior."}),
                ("distill_experience", "mechanism_feedback", MechanismFollowUp,
                 {"interpretation": "Refuted", "next_question": "Does A suffice?",
                  "suggested_change": "Isolate A", "expected_observation": "A differs"}),
            ],
            "dualevolve": [
                ("build_plan", "dualevolve_plan", PlanDetails, plan),
                ("apply_update", "dualevolve_orchestration", EditMenu, {}),
            ],
        }.items():
            cfg = load_config(ROOT / f"hstu_{paper}.yaml")
            with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
                source = store.run_dir / "source"
                source.mkdir()
                cfg.scenario.repository = source
                ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=cfg.scenario)
                request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
                services = MethodServices(cfg, store, StructuredResponse(), runner=EvidenceRunner())
                for step, method, response_type, response in leaves:
                    for harness in ("direct_llm", "mini_swe"):
                        on = {f"{step}.{method}": harness}
                        choice = registry.harnesses.resolve(step, method, on)
                        self.assertEqual(choice, harness)
                        capability = registry.harnesses.method_capability(step, method)
                        _, bind = registry.harnesses.factories[choice, capability]
                        bound = bind(services, request, method)
                        parsed = bound.reasoner.complete("structured_output", {"response": response}, response_type)
                        self.assertEqual(parsed, response_type.model_validate(response))

    def test_qualified_method_options_match_registry_precedence(self):
        config = load_config(ROOT / "hstu_recrsi.yaml")
        config.method_configs["retrieve_knowledge.mech_space"] = {"max_targets": 3}
        build_registry().selected(config)
        with TemporaryDirectory() as temp, RunStore(Path(temp)) as store:
            method = MechSpaceProvider(MethodServices(config, store, reasoner=None))
            self.assertEqual(method.config.max_targets, 3)

    def test_config_rejects_unselected_and_nonfinite_options(self):
        registry = build_registry()
        cfg = load_config(ROOT / "hstu_dualevolve.yaml")
        cfg.method_configs["dualevolve"]["noise_floor"] = float("inf")
        with self.assertRaises(ValueError):
            registry.selected(cfg)
        cfg = load_config(ROOT / "hstu_recrsi.yaml")
        cfg.method_configs["dualevolve"] = {"beam_widths": [1]}
        with self.assertRaisesRegex(ValueError, "unselected"):
            registry.selected(cfg)
