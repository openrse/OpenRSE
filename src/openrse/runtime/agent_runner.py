"""One delegated task per mini-swe-agent instance, with explicit output validation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from openrse.contracts import AgentTask, AgentTaskResult, ModelConfig
from openrse.runtime.context import context_packet, source_snapshot
from openrse.runtime.llm import classify_api_error
from openrse.runtime.submission import submit_result
from openrse.runtime.llm import is_transient_provider_error, retry_transient_provider
from openrse.runtime.workspace import source_digest
from openrse.runtime.environment import HostEnvironment, IsolatedEnvironment
from openrse.runtime.llm import ModelConfigurationError, provider_kwargs, provider_secrets, redact, response_cost, response_usage
from openrse.runtime.submission import DelegatedBudgetExceeded, SubmissionGate, validate_submission as _validate_submission


from openrse.runtime.budget import begin_provider, call_context, end_provider


class ProviderRequestError(RuntimeError):
    """Sanitized provider failure; upstream must not log the raw exception."""
    def __init__(self, error):
        self.category = error.diagnostic["category"]
        super().__init__(str(error))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")




class _BudgetedModel:
    def __init__(self, model, ledger, state: dict, request: AgentTask, deadline: float, *, exploration_deadline=None):
        self.model, self.ledger, self.state = model, ledger, state
        self.request, self.deadline = request, deadline
        self.handoff_stage = "explore" if exploration_deadline is not None else None
        self.stage_deadline = deadline if exploration_deadline is None else exploration_deadline
        self.stage_call_limit = (request.step_limit if exploration_deadline is None else
                                 min(request.handoff.exploration_calls, max(0, request.step_limit - request.handoff.submission_calls)))
        self.exploration_calls = None
        self.exploration_stop = None
        self.last_provider_error = None
        # Pinned mini v2 retries inside query(). Account at its actual provider-call
        # boundary so a transport retry cannot silently escape the shared ledger.
        provider_query = model._query
        self.last_response_seconds = 0.0

        def bounded_provider_query(messages, **kwargs):
            return self._query_with_retries(provider_query, messages, **kwargs)

        model._query = bounded_provider_query
        # Limits stop upstream's transport retry loop immediately.
        from openrse.runtime.budget import BudgetExceeded
        from minisweagent.exceptions import LimitsExceeded

        model.abort_exceptions = list(model.abort_exceptions) + [BudgetExceeded, LimitsExceeded, ProviderRequestError]
        self.configured_timeout = model.config.model_kwargs.get("timeout", 60)

    def __getattr__(self, name):
        return getattr(self.model, name)

    def query(self, messages, **kwargs):
        return self.model.query(messages, **kwargs)

    def _remaining_seconds(self):
        return min(self.stage_deadline - time.monotonic(), self.ledger.remaining_seconds())

    def _remaining_calls(self):
        remaining = self.stage_call_limit - self.state["calls"]
        return min(remaining, self.ledger.remaining_calls()) if hasattr(self.ledger, "remaining_calls") else remaining

    def _charged_query(self, provider_query, messages, **kwargs):
        self._check_request()
        remaining = self._remaining_calls()
        seconds = self._remaining_seconds()
        if self.handoff_stage is None and (remaining <= 5 or seconds < max(35, 3 * self.last_response_seconds)):
            messages = [*messages, {"role": "user", "content": (
                f"Remaining provider calls including this one: {remaining}. Time remaining: {max(0, int(seconds))} seconds. "
                "Use the evidence already collected, including any previous checks. Inspect only facts still "
                "needed to support your handoff. Skip repeated directory listings. If a submission was rejected, "
                "correct its validation error. Write result.json and, on success, run "
                "openrse_submit in the same Bash tool call."
                + (" This is your final call." if remaining == 1 else ""))}]
        kwargs["timeout"] = max(0.001, min(self.configured_timeout, seconds))
        token = None
        if self.handoff_stage is not None:
            token = call_context.set({**call_context.get(), f"{self.request.handoff.name}_stage": self.handoff_stage})
        try:
            attempt_id = begin_provider(self.ledger, self.request.task_id)
        finally:
            if token is not None:
                call_context.reset(token)
        self.state["calls"] += 1
        started = time.monotonic()
        try:
            response = provider_query(messages, **kwargs)
        except Exception as exc:
            end_provider(self.ledger, attempt_id, None, status="provider_error")
            error = classify_api_error(exc)
            if self.handoff_stage is not None:
                self.last_provider_error = {"task_id": self.request.task_id, "call_id": attempt_id,
                    "stage": self.handoff_stage, "category": error.diagnostic["category"],
                    "http_status": error.diagnostic["http_status"]}
                store = getattr(self.ledger, "store", None)
                if store is not None:
                    store.add_event(f"{self.request.handoff.name}_provider_error", self.last_provider_error)
            raise error from None
        self.last_response_seconds = time.monotonic() - started
        import litellm

        cost = response_cost(litellm, response, self.model.config.model_name)
        self.state["cost"] += cost or 0.0
        end_provider(self.ledger, attempt_id, cost, tokens=response_usage(response))
        return response

    def _query_with_retries(self, provider_query, messages, **kwargs):
        from openrse.runtime.llm import ApiRequestError

        try:
            return retry_transient_provider(lambda: self._charged_query(provider_query, messages, **kwargs),
                self.ledger, check=self._check_request, role=self.request.task_id,
                remaining_seconds=self._remaining_seconds if self.handoff_stage is not None else None)
        except ApiRequestError as exc:
            if (self.handoff_stage == "explore" and is_transient_provider_error(exc)
                    and self.state["calls"] < self.request.step_limit and time.monotonic() < self.deadline):
                self._end_exploration("provider_error")
            raise ProviderRequestError(exc) from None

    def begin_submission(self):
        self.handoff_stage = "submit"
        self.exploration_calls = self.state["calls"]
        self.stage_call_limit = min(self.request.step_limit, self.exploration_calls + self.request.handoff.submission_calls)
        self.stage_deadline = min(self.deadline, time.monotonic() + self.request.handoff.phase_seconds)

    def submission_query(self, provider_query, messages, **kwargs):
        response = self._query_with_retries(provider_query, messages, **kwargs)
        if self._remaining_seconds() <= 0:
            from minisweagent.exceptions import LimitsExceeded

            raise LimitsExceeded({"role": "exit", "content": "Submission deadline reached.",
                "extra": {"exit_status": "LimitsExceeded", "submission": "", "stop_reason": "task_time_limit"}})
        return response

    def can_retry_submission(self):
        return self._remaining_calls() > 0 and self._remaining_seconds() > 0

    def handoff_diagnostics(self):
        if self.handoff_stage is None:
            return {}
        explored = self.state["calls"] if self.exploration_calls is None else self.exploration_calls
        return {"reasoning_handoff": {"name": self.request.handoff.name,
                "exploration_calls": explored, "submission_calls": self.state["calls"] - explored,
                "exploration_stop": self.exploration_stop, "last_provider_error": self.last_provider_error}}

    def _end_exploration(self, reason):
        from minisweagent.exceptions import LimitsExceeded

        self.exploration_stop = reason
        raise LimitsExceeded({"role": "exit", "content": "Exploration ended.",
            "extra": {"exit_status": "ExplorationEnded", "submission": "", "stop_reason": reason}}) from None

    def _check_request(self):
        from minisweagent.exceptions import LimitsExceeded

        self.ledger.check()
        reason = None
        if self.state["calls"] >= self.request.step_limit:
            reason = "task_call_limit"
        elif time.monotonic() >= self.deadline:
            reason = "task_time_limit"
        elif self.request.cost_limit is not None and self.request.cost_limit > 0 and self.state["cost"] >= self.request.cost_limit:
            reason = "task_cost_limit"
        elif self._remaining_calls() <= 0:
            reason = "task_call_limit"
        elif self._remaining_seconds() <= 0:
            reason = "task_time_limit"
        if self.handoff_stage == "explore" and reason and reason != "task_cost_limit":
            if self.state["calls"] < self.request.step_limit and time.monotonic() < self.deadline:
                self._end_exploration(reason)
        if reason:
            raise LimitsExceeded({"role": "exit", "content": "Delegated task limit reached.",
                                  "extra": {"exit_status": "LimitsExceeded", "submission": "", "stop_reason": reason}})


class MiniAgentRunner:
    def __init__(self, model_config: ModelConfig, ledger):
        self.config, self.ledger = model_config, ledger

    def run(self, request: AgentTask) -> AgentTaskResult:
        if self.config.backend != "litellm":
            raise ModelConfigurationError("MiniAgentRunner requires backend: litellm.")
        self.ledger.check()
        kwargs = provider_kwargs(self.config)
        try:
            from minisweagent.agents.default import DefaultAgent
            from minisweagent.exceptions import LimitsExceeded
            from minisweagent.models import get_model
        except ImportError as exc:
            raise ModelConfigurationError("Install OpenRSE's agent extra to enable mini-swe-agent.") from exc
        request.workspace.resolve(strict=True)
        request.output_dir.mkdir(parents=True, exist_ok=True)
        if request.output_dir.resolve().is_relative_to(request.workspace.resolve()):
            raise ValueError("Subagent output_dir must be outside the source workspace.")
        result_path = request.output_dir / "result.json"
        trajectory = request.output_dir / "trajectory.json"
        if request.isolated:
            from openrse.runtime.isolation import validate_mount_tree
            validate_mount_tree(request.workspace)
        before = source_snapshot(request.workspace)
        starting_digest = source_digest(request.workspace) if request.isolated else None
        secrets = provider_secrets(self.config)
        duration = min(request.timeout_seconds, self.ledger.remaining_seconds())
        started = time.monotonic()
        exploration_deadline = None
        if request.handoff is not None:
            if request.role != "reasoner" or request.response_type is None:
                raise ValueError("Bounded handoff requires a typed reasoning task.")
            request = request.model_copy(update={"step_limit": min(request.step_limit, request.handoff.exploration_calls + request.handoff.submission_calls)})
            duration = min(duration, request.handoff.phase_seconds * 2)
            exploration_deadline = started + duration / 2
        deadline = started + duration
        state = {"calls": 0, "cost": 0.0}
        prompt_path = Path(__file__).parents[1] / "prompts" / "roles" / f"{request.role}.md"
        system_prompt = prompt_path.read_text(encoding="utf-8")

        class SavedAgent(DefaultAgent):
            def save(agent_self, path, *extra_dicts):
                data = redact(agent_self.serialize(*extra_dicts), secrets)
                if path:
                    _write(Path(path), data)
                return data

        remaining = min(deadline - time.monotonic(), self.ledger.remaining_seconds())
        kwargs["timeout"] = min(self.config.timeout_seconds, max(0.001, remaining))
        # Keep the native tool parser and loop; validate at the environment's submit boundary.
        model = get_model(self.config.model_name, config={
            "model_class": "litellm", "model_kwargs": kwargs, "cost_tracking": "ignore_errors",
            "observation_template": "<returncode>{{output.returncode}}</returncode>\n"
            "<output>{{output.output[:12000]}}</output>\n<error>{{output.exception_info}}</error>",
        })
        model = _BudgetedModel(model, self.ledger, state, request, deadline, exploration_deadline=exploration_deadline)
        command_timeout = min(30, max(0.001, remaining))
        inbox = None
        tool_deadline = deadline if exploration_deadline is None else exploration_deadline
        if request.isolated:
            inbox = request.output_dir / "submission"
            inbox.mkdir(exist_ok=True)
            host = IsolatedEnvironment(request.workspace, inbox, request.role, command_timeout, tool_deadline,
                request.context.get("task"), evidence_mounts=request.context.get("_evidence_mounts"))
        else:
            host = HostEnvironment(request.workspace, timeout=command_timeout,
                                   secret_env_names=(self.config.api_key_env, self.config.api_base_env), deadline=tool_deadline)
        gate = SubmissionGate(host, request, before, secrets, self.ledger, submission_dir=inbox)
        agent = SavedAgent(model, gate, system_template=system_prompt, instance_template="{{ task }}",
                           step_limit=request.step_limit, cost_limit=0,
                           wall_time_limit_seconds=max(1, int(remaining)), output_path=trajectory)

        def finish(status, error=None, termination=None, stop_reason=None):
            from openrse.runtime.workspace import file_digest
            if any(not Path(path).is_file() or file_digest(Path(path)) != digest
                   for path, digest in request.context.get("_evidence_hashes", {}).items()):
                status, error, termination = "failed", "Coding agent changed read-only evidence", "runtime_error"
            diagnostics = redact(gate.diagnostics() | {"calls": state["calls"], "step_limit": request.step_limit,
                                 "termination": termination, "stop_reason": stop_reason}
                                 | model.handoff_diagnostics(), secrets)
            submission = gate.submission
            if starting_digest is not None and status=="success":
                after=source_snapshot(request.workspace)
                diagnostics["workspace"]={"before":starting_digest,"after":source_digest(request.workspace),
                    "changed_files":sorted(Path(name).as_posix() for name in before.keys() | after.keys()
                                           if before.get(name)!=after.get(name))}
            result = AgentTaskResult(task_id=request.task_id, status=status,
                summary=submission.summary if submission is not None and status == "success" else "",
                data=submission.data if submission is not None and status == "success" else {},
                trajectory=trajectory, error=error, diagnostics=diagnostics)
            safe = redact(result.model_dump(mode="json"), secrets)
            _write(request.output_dir / "agent-result.json", safe)
            if exploration_deadline is not None:
                agent.save(trajectory, {"reasoning_handoff": diagnostics["reasoning_handoff"] | {
                    "termination": termination, "stop_reason": stop_reason}})
            store = getattr(self.ledger, "store", None)
            if store is not None:
                store.set(f"agent_task:{request.task_id}", safe)
                store.add_event("agent_task", {"task_id": request.task_id, "status": status,
                                               "diagnostics": diagnostics})
            return AgentTaskResult.model_validate(safe)

        public_context = {key: value for key, value in request.context.items() if not key.startswith("_evidence_")}
        task = context_packet(request.goal, public_context | ({"task_python": "python"} if request.isolated else {}) | {"role":request.role}, result_path.resolve(), request.task_id,
                              request.workspace, call_limit=request.step_limit, isolated=request.isolated,
                              response_schema=request.response_type.model_json_schema() if request.response_type is not None else None)
        try:
            exit_info = agent.run(task)
            if exit_info.get("exit_status") == "ExplorationEnded":
                store = getattr(self.ledger, "store", None)
                if store is not None:
                    store.add_event(f"{request.handoff.name}_submission_started", {"task_id": request.task_id,
                        "exploration_calls": state["calls"], "reason": exit_info["stop_reason"]})
                exit_info = submit_result(model, self.config, request, gate, agent.messages)
        except LimitsExceeded as exc:
            exit_info = exc.messages[-1]["extra"]
        except Exception as exc:
            from openrse.runtime.budget import BudgetExceeded
            if isinstance(exc, BudgetExceeded):
                result = finish("failed", str(exc), "BudgetExceeded", getattr(exc, "scope", "run_budget"))
                raise DelegatedBudgetExceeded(exc, result) from exc
            if isinstance(exc, ProviderRequestError):
                termination = "provider_timeout" if exc.category == "timeout" else "runtime_error"
                return finish("failed", str(exc), termination, "provider_error")
            return finish("failed", f"Agent runtime failed ({type(exc).__name__}).", "runtime_error")
        termination = exit_info.get("exit_status")
        if termination != "Submitted" or gate.submission is None:
            reasons = {"LimitsExceeded": "task_call_limit", "TimeExceeded": "task_time_limit",
                       "InvalidSubmission": "submission_validation"}
            reason = exit_info.get("stop_reason") or reasons.get(termination, termination)
            return finish("failed", f"Agent stopped without an accepted submission ({reason}).", termination, reason)
        _write(result_path, redact(gate.submission.model_dump(mode="json"), secrets))
        return finish("success", termination="Submitted")
