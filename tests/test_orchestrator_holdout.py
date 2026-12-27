"""Regression tests for holdout failures inside the controller error boundary."""

from contextlib import nullcontext
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openrse.contracts import (
    AppConfig,
    ArtifactBundle,
    BudgetConfig,
    CommandSpec,
    ExperimentResult,
    ModelConfig,
    ScenarioSpec,
)
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.budget import budget_session
from openrse.runtime.jobs import LocalJobRunner
from openrse.runtime.workspace import file_digest, source_digest
from openrse.store import RunStore


PROTOCOL_ID = "holdout-test/protocol/v1"


class FakeHoldoutAdapter:
    """Adapter shape that exposes only the holdout_command seam."""

    def __init__(self, argv):
        self.argv = argv
        self.calls = []

    def holdout_command(self, workspace, holdout):
        self.calls.append({"workspace": str(workspace), "holdout": str(holdout)})
        return CommandSpec(argv=self.argv, cwd=Path(holdout), timeout_seconds=30)


class FakeBaselineExecution:
    """Stand-in for ExecutionModule: one successful baseline, no LLM or GPU."""

    def __init__(self, services, registry):
        self.services = services

    def run(self, plan, ctx):
        workspace = ctx.run_dir / "fake-baseline-workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "model.py").write_text("VALUE = 1\n", encoding="utf-8")
        artifacts = ctx.run_dir / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        checkpoint = artifacts / "checkpoint.npz"
        checkpoint.write_bytes(b"fake-checkpoint-bytes")
        result = ExperimentResult(
            experiment_id=plan.experiment_id,
            round_id=plan.round_id,
            kind=plan.kind,
            status="success",
            protocol_id=plan.protocol_id,
            checks_passed=True,
            metrics={"mse": 1.0},
            artifacts=ArtifactBundle(
                workspace=workspace,
                files={"checkpoint": checkpoint},
                hashes={"checkpoint": file_digest(checkpoint)},
            ),
            code_version=source_digest(workspace),
        )
        self.services.store.set(f"result:{plan.experiment_id}", result.model_dump(mode="json"))
        return result


class TestHoldoutControllerErrorBoundary(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def build_config(self) -> AppConfig:
        repo = self.base / "fake-repo"
        repo.mkdir(parents=True, exist_ok=True)
        scenario = ScenarioSpec(
            task_id="holdout-test-task",
            adapter="fake_holdout_adapter",
            repository=repo,
            source_mode="legacy",
            executor="local",
            metric="mse",
            direction="min",
            protocol_id=PROTOCOL_ID,
        )
        return AppConfig(
            scenario=scenario,
            model=ModelConfig(model_name="unused-offline"),
            budget=BudgetConfig(
                max_rounds=1,
                max_calls=100,
                max_cost=None,
                wall_time_seconds=120,
            ),
        )

    def run_controller(self, run_name, *, holdout_argv, patch_jobs_run=None):
        config = self.build_config()
        run_dir = self.base / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        # Complete the single configured round so the real loop ends with
        # reason="max_rounds" and reaches the holdout branch.
        with RunStore(run_dir) as seed:
            seed.set("round:001:complete", True)
        adapter = FakeHoldoutAdapter(holdout_argv)
        caught = None
        with mock.patch("openrse.orchestrator.ExecutionModule", FakeBaselineExecution):
            patch_ctx = (
                mock.patch.object(LocalJobRunner, "run", patch_jobs_run)
                if patch_jobs_run is not None
                else nullcontext()
            )
            with patch_ctx:
                try:
                    with (
                        RunStore(run_dir) as store,
                        store.locked(),
                        budget_session(store, config.budget, deadline=time.time() + 120) as ledger,
                    ):
                        ResearchOrchestrator(config, run_dir)._run(
                            store, ledger, [], None, adapter, baseline_only=False
                        )
                except BaseException as exc:  # noqa: BLE001 - assert escaping exception below
                    caught = exc
        with RunStore(run_dir, create=False) as store:
            snapshot = store.snapshot()
        return run_dir, adapter, caught, snapshot

    def assert_failed_with_controller_error(self, adapter, caught, snapshot):
        self.assertIsInstance(caught, RuntimeError)
        state, events = snapshot["state"], snapshot["events"]
        self.assertEqual(state.get("status"), "failed")
        self.assertNotIn("summary", state)
        self.assertIsNone(state.get("export_reason"))
        self.assertNotIn("holdout", state)
        errors = [event for event in events if event["kind"] == "controller_error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["details"], {"error_type": "RuntimeError"})
        self.assertTrue(adapter.calls, "holdout_command was not reached")

    def test_nonzero_holdout_command_marks_run_failed(self):
        run_dir, adapter, caught, snapshot = self.run_controller(
            "nonzero",
            holdout_argv=[sys.executable, "-c", "import sys; sys.exit(2)"],
        )
        self.assert_failed_with_controller_error(adapter, caught, snapshot)
        self.assertEqual(str(caught), "Final held-out evaluation failed")
        self.assertTrue((run_dir / "holdout" / "checkpoint.npz").is_file())
        self.assertTrue((run_dir / "holdout" / "job").is_dir())

    def test_holdout_job_runner_exception_marks_run_failed(self):
        def failing_jobs_run(self, command, output_dir, *, supervised=False):
            raise RuntimeError("simulated holdout job runner failure")

        run_dir, adapter, caught, snapshot = self.run_controller(
            "runner_raises",
            holdout_argv=[sys.executable, "-c", "pass"],
            patch_jobs_run=failing_jobs_run,
        )
        self.assert_failed_with_controller_error(adapter, caught, snapshot)
        self.assertEqual(str(caught), "simulated holdout job runner failure")
        self.assertTrue((run_dir / "holdout" / "checkpoint.npz").is_file())

    def test_successful_holdout_still_records_state_and_publishes(self):
        script = (
            "import json, pathlib; "
            "pathlib.Path('test.json').write_text(json.dumps({'holdout_metric': 0.5}))"
        )
        run_dir, adapter, caught, snapshot = self.run_controller(
            "success",
            holdout_argv=[sys.executable, "-c", script],
        )
        self.assertIsNone(caught)
        state = snapshot["state"]
        self.assertEqual(state.get("holdout"), {"holdout_metric": 0.5, "candidate": "baseline"})
        self.assertEqual(state.get("export_reason"), "max_rounds")
        self.assertEqual(state.get("status"), "completed")
        self.assertEqual(state.get("summary", {}).get("stop_reason"), "max_rounds")
        self.assertTrue((run_dir / "final" / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
