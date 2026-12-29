"""Execution choices for atomic research methods."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4
from openrse.contracts import AgentTask, ReasoningHandoff
from openrse.runtime.budget import agent_limits, call_context, completion_groups, is_feedback_method
from openrse.runtime.research_context import _material, _evidence_views
from openrse.runtime.submission import DelegatedTaskError
from openrse.runtime.llm import provider_secrets, redact


REASONING = {
    "task_diagnostics",
    "explicit_search",
    "learned_generation",
    "evidence_reasoning",
    "model_estimate",
    "training_plan",
    "decoding_plan",
    "feature_plan",
    "model_plan",
    "hypothesis_analysis",
    "reflective_summary",
    "reusable_methods",
    "mechanism_verification",
    "intent_verification",
}


def capability(step, method):
    if step == "run_training" and method == "default":
        # Training itself is programmatic; declared mechanism observations may reason.
        return "reason"
    if method in REASONING:
        return "reason"
    if (
        method == "default"
        and step in {"analyze_repository", "implement_and_check"}
        or method == "intent_verification"
    ):
        return "code"
    return "program"


class MiniReasoner:
    def __init__(self, services, request, method, *, budget_group=None):
        self.services, self.request, self.method = services, request, method
        self.budget_group = budget_group

    def complete(self, task, payload, response_type):
        handoff = ReasoningHandoff.model_validate(payload["_handoff"]) if "_handoff" in payload else None
        active_step = call_context.get().get("step", "")
        is_feedback = (
            self.budget_group == "feedback"
            or is_feedback_method(active_step, self.method)
            or self.method in {"hypothesis_analysis", "reflective_summary", "reusable_methods", "segment_diagnostics"}
        )
        limits = agent_limits(self.services.config, getattr(self.services.runner, "ledger", None),
            pending_groups=completion_groups(
                self.services.config, self.request,
                purpose="check" if task.startswith(("resolve_", "repair_")) else
                    "feedback" if is_feedback else "implementation",
                kind="intent" if "intent" in task else "mechanism"),
            purpose="check" if task.startswith(("resolve_", "repair_")) else self.method,
            call_cap=handoff.exploration_calls + handoff.submission_calls if handoff else None,
            time_cap=2 * handoff.phase_seconds if handoff else None)
        ctx = self.request.ctx
        task_id = f"{ctx.round_id}-{self.method}-{uuid4().hex[:12]}"
        directory = ctx.run_dir / "rounds" / ctx.round_id / "agents" / task_id
        # Inspect a private evidence packet. Reasoning must not write into a champion workspace.
        workspace = directory / "evidence"
        workspace.mkdir(parents=True)
        from openrse.runtime.research_context import request_research_context
        facts = request_research_context(self.services, self.request)
        from openrse.workflow import write_json

        model = self.services.config.model
        secrets = provider_secrets(model)
        mounts, hashes = {}, {}
        if ctx.scenario.source_mode == "source":
            payload, facts, mounts, hashes = _evidence_views(self.request, payload, workspace, facts, secrets)
        facts = redact(facts, secrets)
        packet = {**payload, "research_context": facts} if ctx.scenario.source_mode == "source" else payload
        packet = redact(packet, secrets)
        if handoff is not None:
            handoff = ReasoningHandoff.model_validate(packet.pop("_handoff"))
        write_json(workspace / "input.json", packet)
        context = {"schema": response_type.model_json_schema(),
                   "task_python": "python" if ctx.scenario.docker_source else ctx.scenario.python,
                   "task": facts["task"], "_evidence_mounts": mounts}
        if task.startswith(("resolve_", "repair_")):
            supplied = packet.get("input", {})
            context["observer_tool"] = {
                "helper": supplied.get("check_helper"),
                "usage": "<task_python> -I -B <helper> --check <submission/check.py> <evidence/input.json> "
                         "--name <observation_id> --shared-directory <submission/shared>",
                "environment": "Same filtered environment, interpreter, CPU device and timeout as the final observer.",
                "output": "stdout is the checker's JSON; nonzero exit and stderr are execution errors.",
            }
        inspection = "Read input.json; inspect source/ and run bounded diagnostics when evidence is missing. "
        if task.startswith(("resolve_", "repair_")):
            inspection = (
                "Start with input.json's required_ids, source_diff and prior_checks. Reuse existing loaders and "
                "fixtures before writing new ones. Use observer_tool to self-check in the final CPU environment. "
                "The input contains the complete submission schema and checker protocol; do not rediscover "
                "OpenRSE internals. Generate the smallest program that answers the frozen question. "
                "Inspect only the source facts still missing, then submit. "
            )
        if handoff is not None:
            context["handoff_evidence"] = handoff.evidence
            inspection = handoff.inspection
        result = self.services.runner.run(
            AgentTask(
                task_id=task_id,
                role="reasoner",
                isolated=ctx.scenario.docker_source,
                goal=f"Perform {task}. " + inspection +
                     "Do not modify the source view. Write scratch programs only in the submission directory. "
                     "Use the visible evidence paths in research_context. Cite /evidence files under data.references, "
                     "not data.files or data.artifacts. "
                     "Read research_context.command_logs and evidence_sources for the exact current source, run, experiment and attempt. "
                     "Search only the supplied source, parent and evidence views; do not search the project root, build directories or other runs. "
                     "Unavailable logs are missing evidence: report that limitation instead of substituting another experiment's logs. "
                     "Submit the typed output under data.result. Distinguish measured facts from hypotheses.",
                response_type=response_type,
                workspace=workspace,
                output_dir=directory / "submission",
                context=context,
                handoff=handoff,
                **limits,
            )
        )
        from openrse.runtime.workspace import file_digest
        if any(not Path(path).is_file() or file_digest(Path(path)) != digest for path, digest in hashes.items()):
            raise ValueError("Research reasoning changed read-only evidence")
        if result.status != "success":
            raise DelegatedTaskError(result)
        return response_type.model_validate(redact(result.data["result"], secrets))


class EvidenceReasoner:
    """Direct inference gets the same facts, without claiming tool exploration."""
    def __init__(self, services, request):
        self.services, self.request = services, request

    def complete(self, task, payload, response_type):
        model = self.services.config.model
        secrets = provider_secrets(model)
        task = redact(task, secrets)
        if self.request.ctx.scenario.source_mode == "source":
            from openrse.runtime.research_context import request_research_context
            from openrse.runtime.workspace import source_digest
            facts = request_research_context(self.services, self.request)
            source, _ = _material(self.request)
            if not source.is_dir():
                raise ValueError("The research decision's candidate source is missing")
            facts.update(repository=str(source.resolve()), source_sha256=source_digest(source))
            directory = self.request.ctx.run_dir / "rounds" / self.request.ctx.round_id / "agents" / ("direct-evidence-" + uuid4().hex[:12])
            directory.mkdir(parents=True)
            payload, facts, _, _ = _evidence_views(self.request, payload, directory, facts,
                secrets, coding=True, native=True)
            payload = {**payload, "research_context": facts}
        payload = redact({k: v for k, v in payload.items() if k != "_handoff"}, secrets)
        result = self.services.reasoner.complete(task, payload, response_type)
        sanitized = redact(result.model_dump(mode="json"), secrets) if hasattr(result, "model_dump") else redact(result, secrets)
        return response_type.model_validate(sanitized)


class HarnessRegistry:
    def __init__(self):
        self.factories = {}
        self._method_capabilities: dict[tuple[str, str], str] = {}
        self._budget_groups: dict[tuple[str, str], str | None] = {}
        self.register("direct_llm", "2", "reason", lambda services, request, method:
                      replace(services, reasoner=EvidenceReasoner(services, request)))
        self.register("mini_swe", "2", "code", lambda services, request, method:
                      replace(services, reasoner=MiniReasoner(
                          services, request, method,
                          budget_group=self._budget_groups.get((call_context.get().get("step", ""), method)),
                      )))
        self.register(
            "mini_swe",
            "2",
            "reason",
            lambda services, request, method: replace(
                services, reasoner=MiniReasoner(
                    services, request, method,
                    budget_group=self._budget_groups.get((call_context.get().get("step", ""), method)),
                )
            ),
        )

    def register_method(self, step: str, method: str, method_capability: str, *, budget_group: str | None = None) -> None:
        if method_capability not in {"program", "reason", "code"}:
            raise ValueError(f"Unsupported method capability: {method_capability}")
        self._method_capabilities[(step, method)] = method_capability
        self._budget_groups[(step, method)] = budget_group

    def method_capability(self, step: str, method: str) -> str:
        return self._method_capabilities.get((step, method)) or capability(step, method)

    def register(self, name, version, capability, factory):
        key = name, capability
        if key in self.factories or not callable(factory):
            raise ValueError(f"Invalid harness registration: {key}")
        self.factories[key] = version, factory

    def choices(self, step, method):
        needed = self.method_capability(step, method)
        return [name for name, cap in self.factories if cap == needed]

    def resolve(self, step, method, overrides, *, default="mini_swe"):
        if step == "analyze_result" and method == "segment_diagnostics":
            # Historical configs selected an LLM for grouping. Fixed task
            # diagnostics now run as a program through the same method ID.
            return None
        options = self.choices(step, method)
        name = overrides.get(f"{step}.{method}", default if default in options else options[0] if options else None)
        if name is not None and name not in options:
            raise ValueError(f"Incompatible harness {name} for {step}.{method}")
        return name
