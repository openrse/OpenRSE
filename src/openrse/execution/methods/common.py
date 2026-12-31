"""Execution common method implementations."""
from pathlib import Path
from openrse.execution.interfaces import FrameworkFailure
from openrse.execution.interfaces import CandidateFailure
from openrse.runtime.llm import provider_secrets, redact


def task_context(services, scenario):
    provider = getattr(services.adapter, "agent_context", None)
    return provider(scenario) if callable(provider) else {}


def agent_limits(services, scenario, *, analyze=False, retry=False, needs_implementation=True, request=None):
    from openrse.runtime.budget import agent_limits as limits, completion_groups
    return {**limits(services.config, getattr(services.runner, "ledger", None),
                     analyze=analyze, retry=retry, needs_implementation=needs_implementation,
                     pending_groups=completion_groups(services.config, request) if request else (),
                     purpose="analysis" if analyze else "implementation"),
            "isolated": scenario.docker_source}


def check_job(services, scenario, stage, result):
    if result.returncode == 0 and not result.timed_out:
        return
    # The trusted source supervisor reserves EX_DATAERR for candidate failures.
    # Unknown exits and lost supervisors carry no evidence that a code edit can help.
    typed = scenario.source_mode == "source" and getattr(services.adapter, "trusted_failure_codes", False)
    failure = FrameworkFailure if typed and (result.returncode != 65 or result.timed_out) else CandidateFailure
    raise command_failure(failure, stage, result)


def safe_diagnostic(services, diagnostic):
    return redact(diagnostic, provider_secrets(services.config.model))


def command_failure(failure, stage, outcome):
    path = Path(outcome.log_path)
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 5000))
        excerpt = handle.read().decode("utf-8", errors="replace")
    return failure({"message": f"{stage} failed", "exit_code": outcome.returncode,
                "timed_out": outcome.timed_out, "log": str(path), "excerpt": excerpt,
                "receipt": str(path.parent / "receipt.json")})
