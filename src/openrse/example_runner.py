"""Opt-in execution hints and CLI for standalone OpenRSE examples."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from openrse.methods import MethodRegistry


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


def _with_execution_hints(factory):
    def configured(services, request, method):
        bound = factory(services, request, method)
        return replace(
            bound,
            runner=_PaperRunner(bound.runner),
            reasoner=_PaperCheckReasoner(bound.reasoner),
        )

    return configured


def register_execution_hints(registry: MethodRegistry, paper_id: str) -> None:
    """Keep the per-example harness IDs used in saved runs."""
    harnesses = registry.harnesses
    for name, capability in (("mini_swe", "code"), ("mini_swe", "reason"), ("direct_llm", "reason")):
        _, factory = harnesses.factories[name, capability]
        harnesses.register(f"{paper_id}_{name}", "1", capability, _with_execution_hints(factory))


def configure_execution_hints(task: dict, paper_id: str) -> None:
    """Select the wrapped harnesses for steps 06–08 in this example's task."""
    harnesses = task.setdefault("harnesses", {})
    for step in ("analyze_repository", "implement_and_check", "run_training"):
        method = task.get("methods", {}).get(step, "default")
        key = f"{step}.{method}"
        harness = harnesses.get(key, "mini_swe")
        harnesses[key] = f"{paper_id}_{harness}"


def run_example(task: dict, registry_factory: Callable[[], MethodRegistry], script: str) -> None:
    """Resolve paths relative to the example checkout and run its selected methods."""
    from openrse.config import _resolve_task
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.tasks.autorse.prepare import task_interpreter

    parser = argparse.ArgumentParser(description=task["scenario"]["goal"])
    parser.add_argument("--check", action="store_true", help="Validate method configuration without training")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model", default=os.environ.get("OPENRSE_MODEL"))
    args = parser.parse_args()
    root = Path(script).resolve().parents[1]
    config = _resolve_task(copy.deepcopy(task), root / "configs" / "tasks")
    config.scenario.python = task_interpreter(root, config.scenario.python)
    if args.model:
        config.model.model_name = args.model
    registry = registry_factory()
    selected = registry.selected(config)
    if args.check:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return
    run_dir = args.run_dir or config.run_root / (config.scenario.task_id + "-" + uuid4().hex[:8])
    report = ResearchOrchestrator(config, run_dir, registry=registry).run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("controller_status") == "partial":
        raise SystemExit(1)
