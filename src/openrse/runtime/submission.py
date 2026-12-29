"""Versioned delegated-result contract and correction at the native submit boundary."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openrse.contracts import AgentTask, AgentTaskResult
from openrse.runtime.budget import BudgetExceeded
from openrse.runtime.context import source_snapshot
from openrse.runtime.llm import provider_secrets, redact, schema_feedback, secret_values
from openrse.runtime.credentials import FIXED_CREDENTIAL_ENV_NAMES

SUBMISSION_VERSION = "2"


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class SubmissionValidationError(ValueError):
    def __init__(self, code: str, field: str, message: str, **details):
        self.issue = {"code": code, "field": field, "message": message, **details}
        super().__init__(message)


class DelegatedTaskError(ValueError):
    """Carry only the runner's sanitized failure receipt across a step boundary."""
    def __init__(self, result: AgentTaskResult):
        self.diagnostic = {"task_id": result.task_id, "message": result.error or "Delegated task did not return an accepted result",
                           "trajectory": str(result.trajectory) if result.trajectory else None,
                           "handoff": result.diagnostics}
        super().__init__("Delegated task did not return an accepted result; inspect its handoff receipt.")


class DelegatedBudgetExceeded(BudgetExceeded):
    def __init__(self, cause: BudgetExceeded, result: AgentTaskResult):
        self.diagnostic = DelegatedTaskError(result).diagnostic
        super().__init__(str(cause), scope=cause.scope, budget_key=cause.budget_key)


def validate_submission(request: AgentTask, before: dict[str, str]) -> Submission:
    output = request.output_dir.resolve()
    result = request.output_dir / "result.json"
    if not result.resolve().is_relative_to(output):
        raise SubmissionValidationError("outside_root", "result", "Result must remain in output_dir.")
    try:
        raw = result.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise SubmissionValidationError("unreadable_result", "result", "Write a readable UTF-8 result.json in output_dir.") from None
    try:
        submission = Submission.model_validate_json(raw)
    except ValidationError as exc:
        # Pydantic error text includes input values; only return field locations.
        error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        field = ".".join(map(str, error["loc"])) or "result"
        messages = {
            "extra_forbidden": "Only task_id, summary and data are allowed at top level. "
                "Move extra facts into data, then remove the extra top-level field.",
            "missing": "Include the required task_id and summary strings; data, when present, must be an object.",
            "string_type": "This field must be a JSON string.",
            "dict_type": "This field must be a JSON object.",
            "json_invalid": "Write valid UTF-8 JSON with correctly escaped strings.",
        }
        raise SubmissionValidationError("invalid_schema", field,
            messages.get(error["type"], "Result must match the supplied JSON schema."),
            schema_error=error["type"]) from None
    if submission.task_id != request.task_id:
        raise SubmissionValidationError("task_id_mismatch", "task_id",
                                        "Result task ID does not match the delegated task.", expected=request.task_id)
    for key, root in (("files", request.workspace.resolve()), ("artifacts", output)):
        paths = submission.data.get(key, [])
        if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
            raise SubmissionValidationError("invalid_paths", f"data.{key}", f"{key} must be a list of nonempty file paths.")
        for index, value in enumerate(paths):
            if request.isolated:
                prefix = "/workspace/" if key == "files" else "/submission/"
                if value.startswith(prefix):
                    value = value[len(prefix):]
                    paths[index] = value
            field = f"data.{key}[{index}]"
            try:
                path = Path(value)
                path = path.resolve() if path.is_absolute() else (root / path).resolve()
                inside = path.is_relative_to(root)
                exists = path.is_file()
            except (OSError, ValueError, RuntimeError):
                raise SubmissionValidationError("invalid_path", field, "Use a valid file path.") from None
            root_name = "workspace" if key == "files" else "output_dir"
            if not inside:
                raise SubmissionValidationError("outside_root", field,
                    f"Result reference must stay inside {root_name}.", path=value, root=root.as_posix())
            if not exists:
                raise SubmissionValidationError("missing_artifact", field,
                    f"Result cites a missing artifact. Relative paths in data.{key} start at {root_name}.",
                    path=value, resolved_path=path.as_posix(), root=root.as_posix())
    references = submission.data.get("references", [])
    if not isinstance(references, list) or not all(isinstance(r, str) for r in references):
        raise SubmissionValidationError("invalid_references", "data.references", "references must be a list of informational strings.")
    if request.role in {"repo_analyzer", "reasoner"} and source_snapshot(request.workspace) != before:
        after = source_snapshot(request.workspace)
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        raise SubmissionValidationError("source_modified", "workspace", "Repository analyzer modified source files. Restore them before submitting.", paths=changed[:20])
    if request.response_type is not None:
        # The envelope and business object are separate contracts. Report the
        # missing wrapper before Pydantic's generic model_type error, without
        # guessing where the worker put its answer or moving submitted values.
        schema = request.response_type.model_json_schema()
        details = {
            "schema_pointer": "#/properties/data/properties/result",
            "required_fields": [str(name)[:80] for name in schema.get("required", [])[:40]],
        }
        if "result" not in submission.data:
            raise SubmissionValidationError("missing_business_result", "data.result",
                "data.result is missing. Put the complete business object under data.result, "
                "not directly under data or data.details. Keep task_id, summary and other data fields in their current envelope.",
                **details)
        if submission.data["result"] is None:
            raise SubmissionValidationError("null_business_result", "data.result",
                "data.result is null. Replace it with the complete business JSON object matching the supplied schema.",
                **details)
        if not isinstance(submission.data["result"], dict):
            raise SubmissionValidationError("invalid_business_result_type", "data.result",
                "data.result must be a JSON object, not a list, string, number or boolean. "
                "Put the complete business object at this exact location.", **details)
        try:
            request.response_type.model_validate(submission.data["result"])
        except ValidationError as exc:
            issue = schema_feedback(exc)
            raise SubmissionValidationError("invalid_schema", "data.result",
                "Result must match the supplied business schema; correct the indicated field or required observations.",
                **details, **issue) from None
    return submission


class SubmissionGate:
    """Return invalid submits as tool observations; keep the upstream loop intact."""
    def __init__(self, env, request: AgentTask, before: dict[str, str], secrets: tuple[str, ...], ledger, submission_dir=None):
        self.env, self.request, self.before, self.ledger = env, request, before, ledger
        # Always include fixed stored credential values alongside configured values.
        self.secrets = tuple(dict.fromkeys((
            *(value for value in secrets if value),
            *secret_values(*FIXED_CREDENTIAL_ENV_NAMES),
        )))
        self.working_request = request.model_copy(update={"output_dir": submission_dir}) if submission_dir else request
        self.attempts: list[dict] = []
        self.submission: Submission | None = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _write(self, name: str, value) -> None:
        (self.request.output_dir / name).write_text(
            json.dumps(redact(value, self.secrets), ensure_ascii=False, indent=2), encoding="utf-8")

    def validate_current(self):
        """Apply the same persisted handoff check to shell and structured submits."""
        number = len(self.attempts) + 1
        path = self.working_request.output_dir / "result.json"
        # Preserve every original submission, including invalid JSON, after redaction.
        raw = None
        invalid_encoding = False
        if path.resolve().is_relative_to(self.request.output_dir.resolve()) and path.is_file():
            try:
                raw = path.read_text(encoding="utf-8")
            except UnicodeError:
                raw = path.read_text(encoding="utf-8", errors="replace")
                invalid_encoding = True
            # Also scrub the working submission on failure/budget exhaustion.
            path.write_text(redact(raw, self.secrets), encoding="utf-8")
        self._write(f"submission-{number:02d}.json", {"raw": raw})
        try:
            if invalid_encoding:
                raise SubmissionValidationError("invalid_encoding", "result", "Write result.json as valid UTF-8.")
            self.submission = validate_submission(self.working_request, self.before)
            if self.working_request is not self.request:
                self.submission.data["artifacts"] = [
                    (self.working_request.output_dir / name).resolve().relative_to(self.request.output_dir.resolve()).as_posix()
                    for name in self.submission.data.get("artifacts", [])]
            record = {"attempt": number, "status": "accepted"}
        except SubmissionValidationError as exc:
            record = {"attempt": number, "status": "rejected", "issue": exc.issue}
        record = redact(record, self.secrets)
        self.attempts.append(record)
        self._write("handoff.json", self.diagnostics())
        store = getattr(self.ledger, "store", None)
        if store is not None:
            store.add_event("agent_submission", {"task_id": self.request.task_id, **record})
        import sys
        print(f"[OpenRSE] agent={self.request.task_id} submission={number} {record['status']}"
              + (f" code={record['issue']['code']} field={record['issue']['field']}" if "issue" in record else ""),
              file=sys.stderr, flush=True)
        return record

    def execute(self, action, **kwargs):
        from minisweagent.exceptions import InterruptAgentFlow, Submitted
        try:
            result = self.env.execute(action, **kwargs)
            if isinstance(result, dict):
                result = {**result,
                          "output": redact(result.get("output", ""), self.secrets),
                          "exception_info": redact(result.get("exception_info", ""), self.secrets)}
            return result
        except Submitted:
            record = self.validate_current()
            if self.submission is not None:
                raise
            if record["attempt"] >= 2:
                raise InterruptAgentFlow({"role": "exit", "content": "InvalidSubmission",
                                          "extra": {"exit_status": "InvalidSubmission", "submission": ""}}) from None
            feedback = {"submission_validation": record["issue"],
                        "instruction": "Correct the reported problem using the current workspace and preserved result.json. "
                        "Do not restart the research task or change the selected experiment. If an artifact is missing, "
                        "create/restore the required artifact; if source changed illegally, restore it. "
                        "files paths start at workspace; artifacts paths start at output_dir. "
                        "Keep external/harness citations in data.references (informational only). "
                        "You can correct the file and run openrse_submit on success in the same Bash tool call. "
                        "One correction is allowed within the remaining shared budget."}
            return {"returncode": 1, "output": json.dumps(feedback, ensure_ascii=False),
                    "exception_info": "Submission rejected; see submission_validation."}

    def diagnostics(self) -> dict:
        return {"submission_version": SUBMISSION_VERSION, "attempts": self.attempts}


def _tool_evidence(messages, secrets: tuple[str, ...] = ()):
    """Carry a bounded sample of tool observations into the submit-only turn."""
    if not secrets:
        secrets = secret_values(*FIXED_CREDENTIAL_ENV_NAMES)
    observations = []
    seen = set()
    for message in reversed(messages):
        if message["role"] != "tool":
            continue
        # Redact the complete observation before bounding it, so a credential
        # crossing the 650/230-character boundary cannot leak a fragment.
        text = str(redact(str(message.get("content", "")), secrets)).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        excerpt = text if len(text) <= 900 else text[:650] + "\n[truncated]\n" + text[-230:]
        observations.append({"tool_call_id": redact(str(message.get("tool_call_id", "")), secrets),
                             "observation": excerpt})
        if len(observations) == 8:
            break
    return list(reversed(observations))


def _submission_result(response, tool_name):
    if not response.choices:
        return None
    calls = response.choices[0].message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != tool_name:
        return None
    try:
        result = json.loads(calls[0].function.arguments)
        # Reject non-finite numbers and invalid UTF-8 before writing the gate input.
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError):
        return None
    return result if isinstance(result, dict) else None


def submit_result(model, config, request, gate, exploration_messages):
    """No shell execution is available in this phase; only the existing result gate."""
    import litellm
    from openrse.runtime.llm import provider_kwargs
    from openrse.workflow import write_json

    handoff = request.handoff
    tool_name = handoff.tool_name

    tools = [{"type": "function", "function": {
        "name": tool_name,
        "description": "Submit the typed result using the supplied instructions and collected evidence.",
        "parameters": request.response_type.model_json_schema(),
    }}]
    kwargs = provider_kwargs(config)
    secrets = tuple(dict.fromkeys((
        *provider_secrets(config),
        *(str(kwargs[name]) for name in ("api_key", "api_base") if kwargs.get(name)),
    )))
    packet = redact({"evidence": handoff.evidence,
                     "tool_observations": _tool_evidence(exploration_messages, secrets)}, secrets)
    messages = [
        {"role": "system", "content": redact(handoff.instructions, secrets)},
        {"role": "user", "content": json.dumps(packet, ensure_ascii=False, allow_nan=False)},
    ]
    model.begin_submission()
    while len(gate.attempts) < handoff.submission_calls:
        response = model.submission_query(
            lambda inputs, **options: litellm.completion(model=config.model_name, messages=inputs, tools=tools, **options),
            messages, **kwargs)
        result = _submission_result(response, tool_name)
        summary = result.get(handoff.summary_field, "") if result is not None else ""
        write_json(gate.working_request.output_dir / "result.json", redact({
            "task_id": request.task_id,
            "summary": summary if isinstance(summary, str) else "",
            "data": {"result": result},
        }, secrets))
        record = gate.validate_current()
        if record["status"] == "accepted":
            return {"exit_status": "Submitted"}
        issue = record["issue"]
        messages.append({"role": "user", "content": f"The preceding submission was rejected. Call {tool_name} "
                         "with one complete corrected result. " + json.dumps(issue, ensure_ascii=False)})
        if not model.can_retry_submission():
            break
    return {"exit_status": "InvalidSubmission"}
