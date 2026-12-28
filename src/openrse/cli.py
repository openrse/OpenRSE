import argparse
import getpass
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from openrse.methods import build_registry
from openrse.config import check_model, check_task_runtime, load_config, preview_definition
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore
from openrse.runtime.llm import ApiRequestError
from openrse.runtime.llm import check_api
from openrse.tasks import BUILTIN_TEMPLATES


def _print_plans():
    print(task_matrix())
    custom = sorted(p.stem for p in Path("configs/tasks").glob("*.yaml")
                    if p.name not in BUILTIN_TEMPLATES.values() and p.stem not in BUILTIN_TEMPLATES)
    if custom:
        print("Additional task templates: " + ", ".join(custom))
    return 0


def task_matrix():
    """Render the same resolved phase methods that the named task runner uses."""
    from openrse.tasks.acceptance import preview_task

    plans = {task: preview_task(_research_template(task, preview=True)) for task in BUILTIN_TEMPLATES}
    assigned = {method for plan in plans.values() for method in plan["assigned_methods"]}

    def cell(method):
        if method["components"]:
            return " + ".join(cell(child) for child in method["components"])
        route = {"direct_llm": "D", "mini_swe": "M"}.get(method.get("harness", {}).get("id"), "P")
        if method["step"] == "run_training":
            route = "P + " + route + " checks"
        elif method["method_id"] == "learned_generation":
            route = "P + " + route
        return f"{method['method_id']} [{route}]"

    main = {task: {method["step"]: cell(method) for method in plan["phases"][-1]["methods"]}
            for task, plan in plans.items()}
    lines = [f"{len(plans)} tasks | {len(assigned)} distinct workflow instances", "",
             "D = direct_llm, M = mini_swe, P = program. Training checks invoke the configured harness when required.",
             "", "| main step | " + " | ".join(plans) + " |", "| --- | " + " | ".join("---" for _ in plans) + " |"]
    for step in next(iter(main.values())):
        lines.append("| " + step + " | " + " | ".join(main[task][step] for task in plans) + " |")
    lines.extend(["", "| task | phase | rounds | differences from main |", "| --- | --- | --- | --- |"])
    for task, plan in plans.items():
        for phase in plan["phases"]:
            differences = [f"{method['step']} = {cell(method)}" for method in phase["methods"]
                           if cell(method) != main[task][method["step"]]]
            lines.append(f"| {task} | {phase['label']} | {phase['rounds']} | " + "<br>".join(differences or ["same methods"]) + " |")
    return "\n".join(lines)


def _task_result(report):
    print(f"{'NAMED RUN COMPLETE' if report['ok'] else 'NAMED RUN INCOMPLETE'} | Formal step evidence: "
          f"{report['observed']}/{report['assigned']} | API responses/attempts: "
          f"{report['provider_responses']}/{report['provider_attempts']}")
    print(f"Atomic receipts: {report.get('atomic_receipts', 0)}/{report['assigned']}. "
          "Step receipts do not establish recommendation improvement or causal validity.")
    if not report["ok"]:
        missing = [entry["method"] for entry in report["instances"] if not entry["step_receipts"]]
        if missing:
            print("Awaiting formal step evidence: " + ", ".join(missing))
        for phase in report["phases"]:
            if phase["status"] != "completed":
                print(f"  {phase['label']}: {phase['status']}")
    print(f"Acceptance: {Path(report['run_dir']) / 'acceptance.json'}", flush=True)
    return 0 if report["ok"] else 1


def _research_template(name, *, preview=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use a task template name or --config <path>.")
    root = Path.cwd()
    if name in BUILTIN_TEMPLATES:
        from openrse.tasks.autorse.prepare import load_task_template
        return load_task_template(root, name, preview=preview)
    exact = root / "configs" / "tasks" / f"{name}.yaml"
    if exact.is_file():
        return load_config(exact)
    raise ValueError(f"No task template {exact}. Use --config <path> for another YAML file.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="openrse", description="OpenRSE recommendation research harness")
    sub = parser.add_subparsers(dest="command", required=True)
    methods_parser = sub.add_parser("methods", help="List implemented and planned workflow methods")
    methods_parser.add_argument("--config", type=Path, help="Show protocol compatibility for the configured task")
    credentials_parser = sub.add_parser("configure-api", help="Save Windows credentials once; future runs load them automatically")
    credentials_parser.add_argument("--api-base", default=None)
    credentials_parser.add_argument("--bash", type=Path)
    credentials_parser.add_argument("--status", action="store_true")
    credentials_parser.add_argument("--clear", action="store_true")
    for name in ("run", "baseline", "doctor", "check-api"):
        if name == "run":
            command = sub.add_parser(name, help="Run a recommendation task using the model API")
            target = command.add_mutually_exclusive_group()
            target.add_argument("task", nargs="?", help="Task template name")
            target.add_argument("--config", type=Path, help="Custom research YAML")
            command.add_argument("--plan", action="store_true", help="Preview a research configuration without executing it")
        else:
            command = sub.add_parser(name)
            command.add_argument("--config", type=Path, required=True)
        command.add_argument("--model", help="Override the model ID in this configuration")
        if name != "check-api":
            command.add_argument("--executor", choices=("local", "docker"))
            command.add_argument("--task-python", type=Path, help="Python interpreter for the recommendation task")
    sub.choices["run"].add_argument("--run-dir", type=Path)
    sub.choices["baseline"].add_argument("--run-dir", type=Path)
    for name in ("resume", "inspect"):
        sub.add_parser(name).add_argument("--run-dir", type=Path, required=True)
    sub.choices["resume"].add_argument("--postprocess", action="store_true", help="Recover analysis and evolution from frozen formal measurements")
    continuation = sub.add_parser("continue", help="Start a separately budgeted run from a verified final champion")
    continuation.add_argument("--from-run", type=Path, required=True)
    continuation.add_argument("--run-dir", type=Path, required=True)
    continuation.add_argument("--max-rounds", type=int)
    continuation.add_argument("--max-calls", type=int)
    continuation.add_argument("--max-calls-per-round", type=int)
    continuation.add_argument("--max-cost", type=float)
    continuation.add_argument("--wall-time-seconds", type=float)
    policy = sub.add_parser("prepare-policy", help="Fit an initial action model from measured research runs")
    policy.add_argument("--run-dir", type=Path, action="append", required=True)
    policy.add_argument("--output",type=Path, required=True)
    prepare_parser = sub.add_parser("prepare-tiger", help="Prepare TIGER/Beauty for fixed decoding or independent source retraining")
    prepare_parser.add_argument("--training-mode", choices=["fixed_checkpoint", "retrain"],
                                help="Override preparation mode from the canonical TIGER template")
    prepare_parser.add_argument("--root", type=Path, default=Path.cwd())
    prepare_parser.add_argument("--python", type=Path, required=True)
    ui_parser = sub.add_parser("ui", help="Serve the local research workbench")
    ui_parser.add_argument("--root", type=Path, default=Path.cwd())
    ui_parser.add_argument("--port", type=int, default=8517)
    args = parser.parse_args(argv)
    try:
        if args.command == "continue":
            from openrse.continuation import prepare_continuation
            budget = {key: getattr(args, key) for key in (
                "max_rounds", "max_calls", "max_calls_per_round", "max_cost", "wall_time_seconds") if getattr(args, key) is not None}
            config = prepare_continuation(args.from_run, args.run_dir, budget)
            print(json.dumps(ResearchOrchestrator(config, args.run_dir).run(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "resume" and args.postprocess:
            from openrse.config import load_run_config
            from openrse.postprocess import postprocess
            directory = args.run_dir.resolve()
            report = postprocess(load_run_config(directory),directory)
            print(json.dumps(report,ensure_ascii=False,indent=2))
            return int(not report["complete"])
        if args.command == "resume" and (args.run_dir / "acceptance.json").is_file():
            from openrse.tasks.acceptance import resume_task
            return _task_result(resume_task(args.run_dir))
        if args.command == "run" and not (args.config or args.task):
            if args.plan:
                return _print_plans()
            parser.error("run requires a task name or --config")
        if args.command == "configure-api":
            from openrse.runtime.credentials import credential_status, credentials_path, save_credentials
            if args.clear:
                credentials_path().unlink(missing_ok=True)
                print("Saved OpenRSE credentials removed. Existing process environments are unchanged.")
                return 0
            if args.status:
                print(json.dumps(credential_status(), ensure_ascii=False, indent=2))
                return 0
            base = args.api_base or os.environ.get("OPENRSE_API_BASE")
            if not base:
                raise ValueError("Provide --api-base for your provider, for example https://provider.example/v1.")
            key = os.environ.get("OPENRSE_API_KEY") or getpass.getpass("API Key (hidden input): ")
            bash = str(args.bash.resolve()) if args.bash else os.environ.get("OPENRSE_BASH", "")
            print(json.dumps(save_credentials(key, base, bash), ensure_ascii=False, indent=2))
            return 0
        if args.command == "prepare-policy":
            from openrse.evolution.policy import prepare_policy
            prepare_policy(args.run_dir,args.output)
            return 0
        if args.command == "prepare-tiger":
            from openrse.tasks.tiger.prepare import prepare
            prepare(args.root, args.python.absolute(), training_mode=args.training_mode)
            return 0
        if args.command == "ui":
            from openrse.ui.app import serve
            serve(args.root, args.port)
            return 0
        if args.command == "methods":
            scenario = load_config(args.config).scenario if args.config else None
            print(json.dumps(build_registry().catalog(scenario), ensure_ascii=False, indent=2))
            return 0
        if args.command == "inspect":
            with RunStore(args.run_dir, create=False) as store:
                print(json.dumps(store.snapshot(), ensure_ascii=False, indent=2))
            return 0
        path = args.config if args.command in ("run", "baseline", "doctor", "check-api") else args.run_dir / "config.resolved.yaml"
        if args.command == "resume":
            from openrse.config import load_run_config
            config = load_run_config(args.run_dir)
        elif args.command == "run" and args.task:
            config = _research_template(args.task, preview=args.plan)
        else:
            config = load_config(path)
        if getattr(args, "executor", None):
            config.scenario.executor = args.executor
        if getattr(args, "model", None) is not None:
            config.model.model_name = args.model
        if args.command == "baseline":
            if config.acceptance:
                from openrse.tasks.acceptance import task_plan
                config.harnesses = task_plan(config.scenario.adapter, config)["phases"][-1]["harnesses"]
            config.acceptance = None
        if config.prepare_root and args.command in ("run", "baseline", "doctor") and not getattr(args, "plan", False):
            from openrse.tasks.autorse.prepare import task_interpreter
            config.scenario.python = task_interpreter(config.prepare_root, config.scenario.python, args.task_python)
        elif getattr(args, "task_python", None) is not None:
            config.scenario.python = os.path.abspath(args.task_python)
        if args.command == "run" and args.plan:
            from openrse.tasks.acceptance import preview_task
            plan = preview_task(config) if config.acceptance else {
                "task": config.scenario.task_id, "executor": config.scenario.executor,
                "goal": config.scenario.goal, "budget": config.budget.model_dump(),
                "methods": build_registry().selected(config)}
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        if args.command == "check-api":
            check_model(config)
            result = check_api(config.model)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["json_ok"] else 1
        if args.command == "doctor":
            problems = []
            selected_methods = []
            phases = []
            try:
                if config.acceptance:
                    from openrse.tasks.acceptance import preview_task
                    phases = preview_task(config)["phases"]
                    selected_methods = phases[-1]["methods"]
                else:
                    selected_methods = build_registry().selected(config)
            except (ValueError, NotImplementedError) as exc:
                problems.append(str(exc))
            try:
                check_model(config)
            except ValueError as exc:
                problems.append(str(exc))
            if config.prepare_root is None and not config.scenario.repository.is_dir():
                problems.append("Task repository does not exist.")
            if not Path(config.scenario.python).is_file():
                problems.append("Task Python interpreter does not exist.")
            if config.model.backend == "litellm":
                for package in ("litellm", "minisweagent"):
                    if importlib.util.find_spec(package) is None:
                        problems.append(f"Missing live dependency: {package}; install .[agent].")
            try:
                check_task_runtime(config)
            except ValueError as exc:
                problems.append(str(exc))
            try:
                if config.prepare_root is not None:
                    from openrse.tasks.autorse.prepare import validate_prepare_request
                    validate_prepare_request(config.prepare_root, config.scenario.adapter, config.scenario)
                else:
                    from openrse.tasks import get_adapter
                    task = get_adapter(config.scenario.adapter).inspect(config.scenario)
                    if task.get("ready") is False:
                        problems.append(task["reason"])
            except (ValueError, NotImplementedError, OSError) as exc:
                problems.append(str(exc))
            print(json.dumps({"backend": config.model.backend, "model_name": config.model.model_name,
                "api_key_configured": bool(os.environ.get(config.model.api_key_env)),
                "api_base_configured": bool(os.environ.get(config.model.api_base_env)),
                "methods": selected_methods, "phases": phases, "definition": preview_definition(config), "problems": problems,
                "task_asset_check": "on_run" if config.prepare_root is not None else "local",
                "api_request_sent": False}, ensure_ascii=False, indent=2))
            return 1 if problems else 0
        run_dir = (config.run_root / uuid4().hex[:12]) if args.command in ("run", "baseline") else args.run_dir
        if args.command in ("run", "baseline") and args.run_dir is not None:
            run_dir = args.run_dir.resolve()
            if (run_dir / "state.sqlite").exists():
                raise ValueError("Run directory already contains a research run; use resume or a new directory.")
        baseline_only = args.command == "baseline"
        if args.command in ("run", "baseline"):
            print(f"Task: {config.scenario.task_id} | Executor: {config.scenario.executor} | Run: {run_dir}", file=sys.stderr, flush=True)
        if args.command == "run" and config.acceptance:
            from openrse.tasks.acceptance import run_task
            return _task_result(run_task(config.scenario.adapter, config, run_dir))
        if args.command == "resume":
            with RunStore(run_dir, create=False) as store:
                baseline_only = store.get("run_mode") == "baseline_only"
                summary = ResearchOrchestrator(config, run_dir).archived_summary(store)
                if summary is not None:
                    print(json.dumps(summary, ensure_ascii=False, indent=2))
                    return 0
        print(json.dumps(ResearchOrchestrator(config, run_dir).run(baseline_only=baseline_only), ensure_ascii=False, indent=2))
        return 0
    except ApiRequestError as exc:
        print("OpenRSE: " + str(exc), file=sys.stderr)
        print(json.dumps({"api_diagnostic": exc.diagnostic}, ensure_ascii=False), file=sys.stderr)
        return 1
    except ValidationError as exc:
        # Pydantic's default string includes input_value, possibly an inline secret.
        locations = [".".join(map(str, item["loc"])) for item in exc.errors(include_input=False)]
        print("OpenRSE: invalid configuration/result fields: " + ", ".join(locations), file=sys.stderr)
        return 1
    except (Exception, KeyboardInterrupt) as exc:
        # Provider errors must not print URLs, tokens or raw request bodies.
        safe_types = (ValueError, NotImplementedError, FileNotFoundError)
        message = str(exc) if isinstance(exc, safe_types) and not hasattr(exc, "status_code") else type(exc).__name__
        print(f"OpenRSE: {message}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1

