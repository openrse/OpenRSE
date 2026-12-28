"""Local-only research workbench. The UI reads facts; workers own execution."""

import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import yaml
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from openrse.methods import build_registry
from openrse.config import check_model, load_config, save_config
from openrse.contracts import AppConfig
from openrse.runtime.llm import redact
from openrse.store import RunStore
from openrse.tasks import get_adapter
from openrse.tasks.autorse.prepare import task_interpreter, validate_prepare_request
from openrse.ui.timing import workflow_timing

PHASES = [
    {"label": "01 提议", "nodes": [("resolve_scope", "确定范围"), ("retrieve_knowledge", "获取知识"),
        ("generate_proposals", "生成方案"), ("select_proposal", "选择方案"), ("build_plan", "制定计划")]},
    {"label": "02 执行", "nodes": [("analyze_repository", "分析仓库"), ("implement_and_check", "实现与检查"),
        ("run_training", "训练 / 固定权重复用"), ("evaluate", "固定评测"), ("analyze_result", "分析结果")]},
    {"label": "03 自进化", "nodes": [("select_evidence", "选择反馈"), ("distill_experience", "整理经验"),
        ("apply_update", "应用更新")]},
]
NODES = dict(node for phase in PHASES for node in phase["nodes"])
TEXT_TYPES = {".json", ".yaml", ".yml", ".md", ".log", ".txt", ".diff", ".patch", ".py"}
RUN_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def as_dict(value):
    return value if isinstance(value, dict) else {}


def json_file(path):
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return as_dict(value)


def acceptance_owner(path, runs_root):
    """Return the owning study recorded for a non-main phase, or None when invalid."""
    marker = path / ".acceptance-owner"
    if not marker.is_file():
        return None
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    if not text:
        return None
    recorded = Path(text)
    if not recorded.is_absolute():
        return None
    try:
        owner = recorded.resolve()
    except (OSError, ValueError):
        return None
    if not owner.is_relative_to(runs_root) or not owner.is_dir():
        return None
    return owner


def run_path(root, name):
    if not isinstance(name, str) or any(not RUN_SEGMENT.fullmatch(part) for part in name.split("/")):
        raise ValueError("无效研究编号")
    runs_root = (root / "runs").resolve()
    directory = runs_root.joinpath(*name.split("/")).resolve()
    if not directory.is_relative_to(runs_root) or not directory.is_dir():
        raise ValueError("找不到这次研究")
    return directory


def read_run(directory):
    if (directory / "state.sqlite").is_file():
        with RunStore(directory, create=False) as store:
            # The worker creates tables before publishing its initial state.
            # Keep schema inspection and the snapshot in one read transaction.
            store.connection.execute("BEGIN")
            tables = {row[0] for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if {"state", "events", "memory_updates", "memories"}.issubset(tables):
                return store.snapshot()
    return {"state": {}, "events": [], "memories": []}


def launch_files(directory):
    """Find UI launch metadata, including older runs that kept it beside the journal."""
    external = directory.parent / ".launches" / directory.name
    return external if external.is_dir() else directory


def summarize(directory, raw=None, *, run_id=None):
    raw = read_run(directory) if raw is None else raw
    state = raw["state"]
    config = as_dict(state.get("config"))
    if not config:
        requested = launch_files(directory) / "config.requested.yaml"
        if requested.is_file():
            try:
                config = as_dict(load_config(requested).model_dump(mode="json"))
            except (ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError, OSError):
                config = {}
    scenario = as_dict(config.get("scenario"))
    summary = as_dict(state.get("summary"))
    status = state.get("status", "queued")
    if summary.get("stop_reason") == "cancelled":
        status = "stopped"
    launch = json_file(launch_files(directory) / "launch.json")
    report = json_file(directory / "acceptance.json")
    if report and not summary:
        entries = report.get("phases")
        phases = [p.get("status") for p in entries if isinstance(p, dict)] if isinstance(entries, list) else []
        if "running" in phases:
            status = "running"
        elif any(s in {"failed", "no_api_response", "incomplete", "interrupted"} for s in phases):
            status = "interrupted"
    if not summary and launch and status in {"queued", "running"} and not process_alive(launch.get("pid")):
        status = "interrupted"
    baseline = as_dict(state.get("result:baseline"))
    champion = as_dict(state.get("champion"))
    model_config = as_dict(config.get("model"))
    budget_config = as_dict(config.get("budget"))
    metric = scenario.get("metric", "score")
    events = raw.get("events") or []
    return {"id": run_id or directory.name, "task": scenario.get("task_id", "初始化中"),
        "goal": scenario.get("goal") or scenario.get("task_id", ""), "adapter": scenario.get("adapter"),
        "status": status, "metric": metric, "direction": scenario.get("direction", "max"),
        "protocol": scenario.get("protocol_id"), "model": model_config.get("model_name") or "fake",
        "mode": state.get("run_mode", "research"), "planned_rounds": budget_config.get("max_rounds", 0),
        "baseline": as_dict(baseline.get("metrics")).get(metric),
        "champion": as_dict(champion.get("metrics")).get(metric),
        "budget": state.get("budget", {}), "summary": summary,
        "updated_at": events[-1].get("timestamp") if events and isinstance(events[-1], dict) else directory.stat().st_mtime}


def process_alive(pid):
    if not isinstance(pid, int) or pid < 1:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        ctypes.windll.kernel32.OpenProcess.restype = wintypes.HANDLE
        ctypes.windll.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ctypes.windll.kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulong)]
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def list_runs(root):
    results = []
    runs_root = (root / "runs").resolve()
    for parent, children, _ in os.walk(runs_root):
        path = Path(parent)
        safe_children = []
        for name in children:
            if not RUN_SEGMENT.fullmatch(name):
                continue
            try:
                child = path / name
                if not child.is_symlink() and not getattr(child.lstat(), "st_file_attributes", 0) & 0x400:
                    safe_children.append(name)
            except OSError:
                continue
        children[:] = safe_children
        if path == runs_root:
            continue
        try:
            if (path / "state.sqlite").is_file() or (launch_files(path) / "config.requested.yaml").is_file():
                children.clear()
                results.append(summarize(path, run_id=path.relative_to(runs_root).as_posix()))
        except (ValueError, KeyError, TypeError, AttributeError, OSError, sqlite3.Error, yaml.YAMLError):
            continue
    return sorted(results, key=lambda item: item["updated_at"], reverse=True)


def artifact_text(directory, relative):
    if relative == "worker.log":
        directory = launch_files(directory)
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory) or path.suffix.lower() not in TEXT_TYPES or not path.is_file():
        raise ValueError("找不到可预览的文本产物")
    with path.open("rb") as stream:
        if path.suffix == ".log" and path.stat().st_size > 64000:
            stream.seek(-64000, os.SEEK_END)
            stream.readline()
        content = stream.read(64000)
    return {"path": relative, "text": content.decode("utf-8", errors="replace"), "partial": path.stat().st_size > len(content)}


def workflow(root, name, number=None, node="resolve_scope"):
    directory = run_path(root, name)
    if node not in NODES:
        raise ValueError("未知步骤")
    raw = read_run(directory)
    state, events = raw["state"], raw.get("events", [])
    # Proposal steps persist to SQLite before plan.json creates a round folder.
    round_numbers = {int(p.name) for p in (directory / "rounds").glob("[0-9][0-9][0-9]") if p.is_dir()}
    for event in events:
        identifier = as_dict(event.get("details")).get("round_id", "")
        if isinstance(identifier, str) and re.fullmatch(r"[0-9]{3}", identifier):
            round_numbers.add(int(identifier))
    rounds = sorted(round_numbers)
    number = (max(rounds) if rounds else 0) if number is None else number
    if number < 0 or number > 10000:
        raise ValueError("无效轮次")
    round_id = f"{number:03d}"
    folder = directory / "rounds" / round_id
    context = as_dict(state.get(f"round:{round_id}:context"))
    active = state.get(f"round:{round_id}:active_plan")
    plan_scope = round_id
    proposal_scope = round_id
    if active and active != f"exp-{round_id}":
        plan_scope = f"{round_id}:{active}"
        if re.fullmatch(r"exp-\d+-r\d+", active):
            proposal_scope = f"{round_id}:proposal-r{active.rsplit('-r', 1)[1]}"
    final_result = as_dict(state.get(f"result:{active}")) if active else {}
    attempts = final_result.get("attempts")
    last_attempt = attempts[-1] if isinstance(attempts, list) and attempts and isinstance(attempts[-1], dict) else {}
    attempt_number = last_attempt.get("number", 1)
    attempt_scope = plan_scope if attempt_number == 1 else f"{plan_scope}::attempt-{attempt_number}"
    scopes = dict.fromkeys(NODES, round_id)
    for key in ("resolve_scope", "retrieve_knowledge", "generate_proposals", "select_proposal", "build_plan"):
        scopes[key] = proposal_scope
    scopes["analyze_repository"] = as_dict(last_attempt.get("evidence")).get("repository_scope", plan_scope)
    for key in ("implement_and_check", "run_training", "evaluate", "analyze_result"):
        scopes[key] = attempt_scope
    selected = {key: as_dict(state.get(f"step:{scopes[key]}:{key}")) for key in NODES}
    selected_events = [e for e in events
        if e.get("kind") == "step" and as_dict(e.get("details")).get("round_id") == round_id]
    statuses = {key: value.get("status", "pending") for key, value in selected.items()}
    for event in selected_events:
        details = as_dict(event.get("details"))
        step = details.get("step")
        if step in statuses and as_dict(details.get("details")).get("scope_id", round_id) == scopes.get(step):
            statuses[step] = details.get("status")
    outputs = {key: value.get("output") for key, value in selected.items()}
    training_commits = []
    for key, value in state.items():
        if not key.startswith("training_commit:") or not isinstance(value, dict):
            continue
        identity = as_dict(as_dict(value.get("identity")).get("plan"))
        if identity.get("round_id") != round_id:
            continue
        training_commits.append({"training_complete": True, "log": value.get("log"),
            "required_checks": "complete" if selected["run_training"].get("status") == "success" else "not_complete"})
    plan = as_dict(state.get(f"execution_plan:{active}")) if active else json_file(folder / "plan.json")
    if number == 0:
        plan = plan or as_dict(state.get("execution_plan:baseline"))
    result = final_result or json_file(folder / "result.json")
    previous = as_dict(outputs.get("select_proposal"))
    proposals = as_dict(outputs.get("generate_proposals")).get("proposals", [])
    if not isinstance(proposals, list):
        proposals = []
    chosen = next((p for p in proposals if isinstance(p, dict) and p.get("proposal_id") == previous.get("proposal_id")), None)
    inputs = {
        "resolve_scope": {"scenario": as_dict(state.get("config")).get("scenario"), "round_id": round_id},
        "retrieve_knowledge": {"scope": outputs["resolve_scope"], "champion": context.get("champion"), "memories": context.get("memories", [])},
        "generate_proposals": {"scope": outputs["resolve_scope"], "knowledge": outputs["retrieve_knowledge"],
                               "previous_trial": context.get("previous_trial")},
        "select_proposal": {"proposals": proposals, "knowledge": outputs["retrieve_knowledge"]},
        "build_plan": {"proposal": chosen, "scope": outputs["resolve_scope"], "knowledge": outputs["retrieve_knowledge"]},
        "analyze_repository": {"plan": plan, "workspace": str(folder / "workspace")},
        "implement_and_check": {"plan": plan, "repository": outputs["analyze_repository"]},
        "run_training": {"plan": plan, "implementation": outputs["implement_and_check"], "training_commits": training_commits},
        "evaluate": {"training": outputs["run_training"], "protocol": plan.get("protocol_id")},
        "analyze_result": {"plan": plan, "metrics": outputs["evaluate"], "parent": context.get("champion")},
        "select_evidence": {"result": result}, "distill_experience": {"evidence": outputs["select_evidence"]},
        "apply_update": {"experience": outputs["distill_experience"]},
    }
    links = []
    for path in folder.rglob("*") if folder.is_dir() else []:
        if path.is_file() and path.suffix.lower() in TEXT_TYPES and not {"workspace", "__pycache__"}.intersection(path.relative_to(folder).parts):
            links.append(path.relative_to(directory).as_posix())
    if (launch_files(directory) / "worker.log").is_file():
        links.append("worker.log")
    trends = []
    for key, value in state.items():
        if key.startswith("result:") and isinstance(value, dict):
            try:
                trends.append({"id": value["experiment_id"], "round": int(value["round_id"]),
                    "status": value["status"], "metrics": as_dict(value.get("metrics")), "kind": value["kind"]})
            except (KeyError, TypeError, ValueError):
                continue
    run = summarize(directory, raw, run_id=name)
    return {"run": run, "timing": workflow_timing(directory, events, run),
        "rounds": rounds or [0], "number": number,
        "phases": PHASES, "statuses": statuses, "trends": sorted(trends, key=lambda p: p["round"]),
        "detail": {"node": node, "label": NODES[node], "input": inputs[node], "output": outputs[node],
            "checkpoint": selected[node], "events": [e for e in selected_events if as_dict(e.get("details")).get("step") == node]},
        "context": context, "result": result, "links": sorted(links), "timeline": events[-150:]}


def task_templates(root):
    return {path.relative_to(root).as_posix(): path
            for path in sorted((root / "configs" / "tasks").glob("*.yaml")) if path.is_file()}


def check_task(config):
    scenario = config.scenario
    if config.prepare_root is not None:
        validate_prepare_request(config.prepare_root, scenario.adapter, scenario)
        scenario.python = task_interpreter(config.prepare_root, scenario.python)
    else:
        info = get_adapter(scenario.adapter).inspect(scenario)
        if info.get("ready") is False:
            raise ValueError(info["reason"])


def preview_schedule(config):
    if config.acceptance is not None:
        from openrse.tasks.acceptance import preview_task
        return preview_task(config)
    return {"assigned_methods": [], "phases": [{"label": "main", "rounds": config.budget.max_rounds,
                                                "methods": build_registry().selected(config)}]}


def task_catalog(root):
    tasks = []
    for name, path in task_templates(root).items():
        try:
            config = load_config(path)
            problem = None
            try:
                preview_schedule(config)
                check_task(config)
                check_model(config)
            except (ValueError, NotImplementedError, OSError) as exc:
                problem = str(exc)
            tasks.append({"config": name, "label": config.scenario.task_id, "model": config.model.model_name or "fake",
                "backend": config.model.backend, "rounds": config.budget.max_rounds, "calls": config.budget.max_calls,
                "problem": problem, "ready": problem is None, "prepare_on_run": config.prepare_root is not None,
                "defaults": {"goal": config.scenario.goal, "executor": config.scenario.executor,
                    "methods": config.methods.model_dump(), "harnesses": config.harnesses,
                    "prior_methods": (config.acceptance.prior.methods
                                      if config.acceptance and config.acceptance.prior else None),
                    "definition": config.scenario.model_dump(mode="json", include={
                        "training_mode", "source_mode", "editable_paths", "constraints", "interventions", "knowledge_paths", "behavior_checks"}),
                    "research_inputs": {k: str(getattr(config,k)) if getattr(config,k) else None
                                        for k in ("memory_source","research_checkpoint","policy_observations")},
                    "budget": config.budget.model_dump(), "model": config.model.model_dump(exclude={"api_key_env", "api_base_env"}),
                    "proposal_count": config.proposal_count, "agent_step_limit": config.agent_step_limit,
                    "agent_timeout": config.agent_timeout, "command_timeout": config.scenario.command_timeout},
                "protocol": config.scenario.protocol_id, "constraints": config.scenario.constraints,
                "metric": config.scenario.metric, "adapter": config.scenario.adapter})
        except ValueError:
            continue
    return tasks


class Workbench:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.workers = {}

    def prepare(self, data, *, with_schedule=False):
        allowed = {"config", "goal", "rounds", "calls", "round_calls", "methods", "harnesses", "max_cost", "wall_time_seconds",
                   "proposal_count", "agent_step_limit", "agent_timeout", "command_timeout",
                   "model_name", "max_tokens", "temperature", "model_timeout", "definition", "research_inputs"}
        if set(data) - allowed:
            raise ValueError("未知配置字段：" + ", ".join(sorted(set(data) - allowed)))
        name = data.get("config", "")
        path = task_templates(self.root).get(name) if isinstance(name, str) else None
        if path is None:
            raise ValueError("请选择已存在的任务配置")
        config = load_config(path)
        template_methods = config.methods
        raw = config.model_dump()
        definition = data.get("definition", {})
        if not isinstance(definition, dict) or set(definition) - {
                "training_mode", "source_mode", "executor", "editable_paths", "constraints", "interventions", "knowledge_paths", "behavior_checks"}:
            raise ValueError("任务定义含有未知字段")
        research_inputs = data.get("research_inputs", {})
        if not isinstance(research_inputs, dict) or set(research_inputs) - {
                "memory_source", "research_checkpoint", "policy_observations"}:
            raise ValueError("研究输入含有未知字段")
        raw["scenario"].update(definition)
        raw.update(research_inputs)
        numeric = {"rounds": ("budget", "max_rounds", 100, True),
                   "calls": ("budget", "max_calls", 10000, True),
                   "round_calls": ("budget", "max_calls_per_round", 10000, True),
                   "max_cost": ("budget", "max_cost", 10000, False),
                   "wall_time_seconds": ("budget", "wall_time_seconds", 604800, False),
                   "max_tokens": ("model", "max_tokens", 131072, True),
                   "model_timeout": ("model", "timeout_seconds", 3600, False),
                   "command_timeout": ("scenario", "command_timeout", 604800, True),
                   "proposal_count": (None, "proposal_count", 10, True),
                   "agent_step_limit": (None, "agent_step_limit", 1000, True),
                   "agent_timeout": (None, "agent_timeout", 86400, True)}
        import math
        for field, (section, key, maximum, integer) in numeric.items():
            if field not in data:
                continue
            value = data[field]
            if field == "max_cost" and value is None:
                raw[section][key] = None
                continue
            if (type(value) not in ((int,) if integer else (int, float))
                    or not math.isfinite(value) or not 0 < value <= maximum):
                raise ValueError(f"{field} 超出允许范围")
            (raw[section] if section else raw)[key] = value
        if "temperature" in data:
            value = data["temperature"]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 2):
                raise ValueError("temperature 必须为 0 到 2，或留空")
            raw["model"]["temperature"] = value
        for field in ("goal", "model_name"):
            if field in data:
                if not isinstance(data[field], str) or len(data[field]) > (4000 if field == "goal" else 200):
                    raise ValueError(f"{field} 格式错误")
                raw["scenario" if field == "goal" else "model"][field] = data[field].strip()
        if "harnesses" in data:
            raw["harnesses"] = data["harnesses"]
        if "methods" in data:
            if not isinstance(data["methods"], dict) or set(data["methods"]) - set(raw["methods"]):
                raise ValueError("未知工作流步骤")
            raw["methods"].update(data["methods"])
        config = AppConfig.model_validate(raw)
        if "harnesses" not in data and config.methods != template_methods:
            from openrse.tasks.acceptance import task_harness_targets
            targets = task_harness_targets(config)
            config.harnesses = {key: value for key, value in config.harnesses.items() if key in targets}
        for key in ("memory_source", "research_checkpoint", "policy_observations"):
            value = getattr(config, key)
            if value:
                setattr(config, key, (self.root / value).resolve())
        config.scenario.knowledge_paths = [(self.root / p).resolve() for p in config.scenario.knowledge_paths]
        for observer in config.scenario.behavior_checks:
            observer.script = (self.root / observer.script).resolve()
        if config.acceptance is not None and config.methods != template_methods:
            from openrse.tasks.acceptance import preview_task
            schedule = preview_task(config, check_coverage=False)
            config.acceptance.assigned = schedule["assigned_methods"]
            if not config.acceptance.assigned:
                config.acceptance = None
                schedule = preview_schedule(config)
        else:
            schedule = preview_schedule(config)
        check_task(config)
        check_model(config)
        from openrse.config import check_task_runtime
        check_task_runtime(config)
        return (config, schedule) if with_schedule else config

    def start(self, data):
        with self.lock:
            if any(p.poll() is None for p in self.workers.values()) or any(r["status"] == "running" for r in list_runs(self.root)):
                raise ValueError("已有研究运行中；请等待完成或先停止")
            config = self.prepare(data)
            directory = self.root / "runs" / uuid4().hex[:12]
            directory.mkdir(parents=True)
            # The CLI claims a fresh output directory for each phase. Keep UI files outside it.
            launch = directory.parent / ".launches" / directory.name
            launch.mkdir(parents=True)
            request = launch / "config.requested.yaml"
            config.run_root = self.root / "runs"
            save_config(config, request)
            argv = [sys.executable, "-m", "openrse", "run", "--config", str(request), "--run-dir", str(directory)]
            env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
            with (launch / "worker.log").open("wb") as log:
                process = subprocess.Popen(argv, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    start_new_session=os.name == "posix")
            self.workers[directory.name] = process
            (launch / "launch.json").write_text(json.dumps({"pid": process.pid, "argv": argv}), encoding="utf-8")
            return {"run": directory.name}


def valid_local_request(headers, port):
    host = headers.get("Host", "")
    origin = headers.get("Origin")
    # Bind API access to this loopback origin; reject DNS rebinding hosts.
    return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and (
        not origin or urlsplit(origin).netloc == host)


def make_server(root, port=8517):
    workbench = Workbench(root)
    root = workbench.root
    page_path = Path(__file__).with_name("index.html")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200, html=False):
            secrets = tuple(v for k, v in os.environ.items() if k.endswith(("API_KEY", "API_BASE")))
            body = value.encode("utf-8") if html else json.dumps(redact(value, secrets), ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path.startswith("/api/") and not valid_local_request(self.headers, self.server.server_port):
                    self.reply({"error": "请从本机工作台发起操作"}, 403)
                    return
                if url.path == "/":
                    self.reply(page_path.read_text(encoding="utf-8"), html=True)
                elif url.path == "/health":
                    self.reply({"ok": True})
                elif url.path == "/api/runs":
                    self.reply(list_runs(root))
                elif url.path == "/api/tasks":
                    self.reply(task_catalog(root))
                elif url.path == "/api/methods":
                    self.reply(build_registry().catalog())
                elif url.path == "/api/workflow":
                    self.reply(workflow(root, q["run"], int(q["round"]) if "round" in q else None, q.get("node", "resolve_scope")))
                elif url.path == "/api/artifact":
                    self.reply(artifact_text(run_path(root, q["run"]), q["file"]))
                elif url.path == "/api/compare":
                    pair = [summarize(run_path(root, q[k]), run_id=q[k]) for k in ("a", "b")]
                    compatible = (pair[0]["protocol"], pair[0]["metric"], pair[0]["direction"]) == (pair[1]["protocol"], pair[1]["metric"], pair[1]["direction"])
                    self.reply({"runs": pair, "comparable": compatible})
                else:
                    self.reply({"error": "未知页面"}, 404)
            except sqlite3.Error:
                self.reply({"error": "无法读取这次研究的状态数据库"}, 503)
            except (ValueError, KeyError, OSError) as exc:
                self.reply({"error": str(exc)}, 400)
            except Exception as exc:
                self.reply({"error": str(exc) or "无法处理请求"}, 500)

        def do_POST(self):
            try:
                if not valid_local_request(self.headers, self.server.server_port):
                    self.reply({"error": "请从本机工作台发起操作"}, 403)
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 16384:
                    raise ValueError("需要有效的 JSON 请求")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("需要 JSON 对象")
                if self.path == "/api/preflight":
                    config, schedule = workbench.prepare(data, with_schedule=True)
                    from openrse.config import preview_definition
                    self.reply({"ok": True, "methods": schedule["phases"][-1]["methods"], "schedule": schedule,
                                "budget": config.budget.model_dump(), "task": config.scenario.task_id,
                                "definition": preview_definition(config)})
                elif self.path == "/api/start":
                    self.reply(workbench.start(data))
                elif self.path == "/api/stop":
                    directory = run_path(root, data["run"])
                    runs_root = (root / "runs").resolve()
                    if summarize(directory)["status"] not in {"running", "queued"}:
                        raise ValueError("这次研究没有运行中的任务")
                    report = json_file(directory / "acceptance.json")
                    if report:
                        (directory / "cancel.requested").touch()
                        for phase in report["phases"]:
                            target = run_path(root, data["run"] if phase["label"] == "main"
                                              else data["run"] + "-" + phase["label"])
                            if acceptance_owner(target, runs_root) != directory:
                                raise ValueError("阶段目录属于另一次研究")
                            if phase["status"] in {"pending", "running"}:
                                (target / "cancel.requested").touch()
                    else:
                        request = launch_files(directory) / "config.requested.yaml"
                        if request.exists() and load_config(request).acceptance:
                            raise ValueError("研究阶段正在初始化，请在阶段创建后停止")
                        (directory / "cancel.requested").touch()
                    self.reply({"message": "已请求停止；当前 API 请求返回后结束，训练进程会取消"})
                else:
                    self.reply({"error": "未知操作"}, 404)
            except sqlite3.Error:
                self.reply({"error": "无法读取这次研究的状态数据库"}, 503)
            except (ValueError, KeyError, OSError, NotImplementedError) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)


def serve(root, port=8517):
    with make_server(root, port) as server:
        print(f"OpenRSE workbench: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
