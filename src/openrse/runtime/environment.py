"""Host and container environments for delegated tasks."""

from __future__ import annotations

import os
import secrets
import shlex
import sys
import shutil
import signal
import subprocess
import tempfile
import time
import threading
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


_SAFE_AGENT_ENV_NAMES = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PATHEXT",
    "HOME", "USERPROFILE", "USER", "LOGNAME", "SHELL", "TERM",
    "TEMP", "TMP", "TMPDIR", "TZ", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES",
    "LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES",
    "PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432",
})


def resolve_bash() -> str:
    """Windows uses an explicit native Git Bash, never the WSL launcher."""
    configured = os.environ.get("OPENRSE_BASH")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise ValueError("OPENRSE_BASH must name an existing Bash executable.")
        if os.name == "nt" and "system32" in {part.lower() for part in path.parts}:
            raise ValueError("Use Git Bash for native Windows Python, not the System32 WSL launcher.")
        return str(path)
    if os.name == "nt":
        raise ValueError("Set OPENRSE_BASH to Git's bin/bash.exe for native Windows execution.")
    path = shutil.which("bash")
    if not path:
        raise ValueError("Bash is required for live subagents.")
    return path


def _safe_agent_env(secret_names: tuple[str, ...] = (), extra: dict[str, str] | None = None) -> dict[str, str]:
    """Allowlisted host environment without configured or fixed credential variables."""
    from openrse.runtime.credentials import FIXED_CREDENTIAL_ENV_NAMES
    private_names = {name.upper() for name in (*secret_names, *FIXED_CREDENTIAL_ENV_NAMES) if name}
    child_env = {name: value for name, value in os.environ.items()
                 if name.upper() in _SAFE_AGENT_ENV_NAMES}
    if extra:
        child_env.update(extra)
    return {name: value for name, value in child_env.items()
            if name.upper() not in private_names}


def _agent_shell_secrets(secret_names: tuple[str, ...] = ()) -> tuple[str, ...]:
    from openrse.runtime.llm import secret_values
    from openrse.runtime.credentials import FIXED_CREDENTIAL_ENV_NAMES
    return secret_values(*(*secret_names, *FIXED_CREDENTIAL_ENV_NAMES))


def check_bash() -> str:
    path = resolve_bash()
    # A non-login, non-interactive shell must not read profile/rc startup files.
    command = [path, "--noprofile", "--norc", "-c", "printf openrse-bash-ready"]
    try:
        outcome = subprocess.run(command, env=_safe_agent_env(),
                                 capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError("Configured Bash could not complete its startup check.") from None
    if outcome.returncode != 0 or outcome.stdout.strip() != "openrse-bash-ready":
        raise ValueError("Configured Bash failed its startup check.")
    return path


def _stop_command(process) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        # Git Bash can launch Python grandchildren; terminate the entire task tree.
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            process.kill()
        except OSError:
            pass


def _finish_command(process, lifecycle):
    """Bound tree termination and pipe drainage, including inherited Windows pipes."""
    lifecycle["termination_started"] = time.time()
    _stop_command(process)  # taskkill itself has a ten-second timeout.
    lifecycle["termination_finished"] = time.time()
    try:
        output = process.communicate(timeout=5)
        lifecycle["pipes_closed"] = time.time()
        return output
    except subprocess.TimeoutExpired as exc:
        lifecycle["pipe_drain_timeout"] = time.time()
        # A descendant can retain the write end after its parent exits. Closing a
        # buffered reader can itself wait for its reading thread's lock on Windows.
        def close_pipes():
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        threading.Thread(target=close_pipes, daemon=True).start()
        def decoded(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
        return decoded(exc.output), decoded(exc.stderr)


class HostEnvironmentConfig(BaseModel):
    cwd: str
    timeout: float = 30
    env: dict[str, str] = Field(default_factory=dict)


def run_local_observer(python, arguments, directory, timeout, *, gpu=False):
    """Run a task observer with its selected interpreter and stop its process tree on timeout."""
    from openrse.execution.check_runner import observer_environment
    env = observer_environment(gpu=gpu)
    argv = [python, "-I", "-B", *map(str, arguments)]
    child = subprocess.Popen(argv, cwd=directory, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             start_new_session=os.name == "posix")
    try:
        stdout, stderr = child.communicate(timeout=timeout)
    except BaseException:
        lifecycle = {"pid": child.pid, "interrupted_at": time.time()}
        _finish_command(child, lifecycle)
        (Path(directory) / "observer-process.json").write_text(json.dumps(lifecycle), encoding="utf-8")
        raise
    return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)


class HostEnvironment:
    """Implement the mini-swe-agent v2 Environment protocol without inheriting it."""

    def __init__(
        self, workspace: Path, timeout: float = 30,
        env: dict[str, str] | None = None, secret_env_names: tuple[str, ...] = (),
        deadline: float | None = None,
    ):
        self.config = HostEnvironmentConfig(cwd=str(workspace.resolve()), timeout=timeout,
            env={"PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
        self.secret_env_names = secret_env_names
        self.deadline = deadline

    def execute(self, action: dict, cwd: str = "", *, timeout: float | None = None) -> dict[str, Any]:
        if not isinstance(action.get("command"), str):
            return {"returncode": -1, "output": "", "exception_info": "A string command is required."}
        bash = resolve_bash()
        child_env = _safe_agent_env(self.secret_env_names, self.config.env)
        from openrse.runtime.llm import redact
        secrets = _agent_shell_secrets(self.secret_env_names)
        limit = self.config.timeout if timeout is None else min(timeout, self.config.timeout)
        if self.deadline is not None:
            limit = min(limit, self.deadline - time.monotonic())
        if limit <= 0:
            return {"returncode": -1, "output": "", "exception_info": "Delegated task time budget exhausted."}
        command_file = None
        try:
            command, receipt = _submission_command(action["command"])
            # Non-login, non-interactive shell: never read host profile/rc startup files.
            shell = [bash, "--noprofile", "--norc", "-c"]
            argv = [*shell, command]
            # Git for Windows' bin/bash.exe launcher can silently clip argv near 8 KiB.
            if os.name == "nt" and len(subprocess.list2cmdline(argv).encode("utf-8")) > 4096:
                if "\0" in command:
                    raise ValueError("A Bash command cannot contain NUL.")
                with tempfile.NamedTemporaryFile(prefix="openrse-bash-", delete=False) as handle:
                    command_file = Path(handle.name)
                    handle.write(command.encode("utf-8") + b"\0")
                # read -d '' preserves the complete string, including trailing newlines.
                # Redirect read alone so the agent command still inherits its normal stdin.
                path = shlex.quote(command_file.as_posix())
                argv = [*shell, f"IFS= read -r -d '' __openrse_command < {path} "
                        '&& eval -- "$__openrse_command"']
            process = subprocess.Popen(
                argv, cwd=cwd or self.config.cwd,
                env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", start_new_session=os.name == "posix",
            )
            lifecycle = {"pid": process.pid, "started_at": time.time(), "timeout_seconds": limit}
            try:
                output, _ = process.communicate(timeout=limit)
                result = {"output": output, "returncode": process.returncode, "exception_info": ""}
            except subprocess.TimeoutExpired:
                lifecycle["timed_out_at"] = time.time()
                output, _ = _finish_command(process, lifecycle)
                result = {"output": output, "returncode": -1, "exception_info": "Command timed out."}
            except BaseException:
                _finish_command(process, lifecycle)
                raise
            result["process_lifecycle"] = lifecycle
        except (OSError, ValueError):
            return {"output": "", "returncode": -1, "exception_info": "Could not execute Bash command."}
        finally:
            if command_file is not None:
                command_file.unlink(missing_ok=True)
        # Tool observations are redacted before they can be truncated or persisted.
        result["output"] = redact(result.get("output", ""), secrets)
        result["exception_info"] = redact(result.get("exception_info", ""), secrets)
        return _check_submission(result, receipt)

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        # Never inject the host environment or provider credentials into prompts.
        return {"cwd": self.config.cwd, "system": {"win32":"Windows","linux":"Linux","darwin":"Darwin"}.get(sys.platform,sys.platform), **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": {"cwd": self.config.cwd,
                "timeout": self.config.timeout}, "environment_type": "openrse.HostEnvironment"}}}


_LEGACY_SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def _submission_command(command: str) -> tuple[str, str]:
    # A fresh receipt distinguishes a shell action from copied tool output or logs.
    receipt = f"OPENRSE_SUBMIT_{secrets.token_hex(16)}"
    prelude = f"openrse_submit() {{ builtin printf '\\n%s\\n' '{receipt}'; }}\n"
    if _LEGACY_SUBMIT in command:
        # Bash supplies the unexpanded command here. Only the documented literal
        # echo submits; an echo of file contents, a quoted string or a heredoc does not.
        prelude += (
            "trap '__openrse_command_text=$BASH_COMMAND' DEBUG\n"
            "echo() {\n"
            f"  if [[ $__openrse_command_text == '{_LEGACY_SUBMIT}' ]]; then openrse_submit;\n"
            '  else builtin echo "$@"; fi\n'
            "}\n"
        )
    return prelude + command, receipt


def _check_submission(result, receipt):
    if result["returncode"] == 0:
        for line in result["output"].splitlines(keepends=True):
            if line.rstrip("\r\n") == receipt:
                from minisweagent.exceptions import Submitted

                submission = result["output"].partition(line)[2]
                raise Submitted({"role": "exit", "content": submission,
                                 "extra": {"exit_status": "Submitted", "submission": submission}})
    return result


class IsolatedEnvironment:
    """Each delegated shell sees exactly its source tree and its private submission inbox."""

    def __init__(self, workspace, submission_dir, role, timeout, deadline, policy=None, *, evidence_mounts=None):
        from fnmatch import fnmatchcase
        from openrse.runtime.isolation import Mount, agent_image
        policy = policy or {}
        rules = policy.get("editable_paths") or ["."]
        protected = policy.get("protected", [])
        def matches(relative, entries):
            return any(entry == "." or relative == entry or relative.startswith(entry.rstrip("/") + "/")
                       or fnmatchcase(relative, entry) for entry in entries)
        edit = role == "implementer"
        # Wildcards allow new source files. Mount existing out-of-scope files read-only.
        writable_root = edit and any(rule == "." or any(c in rule for c in "*?[") for rule in rules)
        self.mounts = [Mount(workspace, "/workspace", writable_root), Mount(submission_dir, "/submission", True)]
        if evidence_mounts:
            from pathlib import PurePosixPath
            if role not in {"reasoner", "repo_analyzer", "implementer"} or not isinstance(evidence_mounts, dict):
                raise ValueError("Only research and coding roles can receive read-only evidence mounts")
            for guest, host in sorted(evidence_mounts.items(), key=lambda item: (item[0].count("/"), item[0])):
                target = PurePosixPath(guest)
                if (not guest.startswith("/evidence/") or ".." in target.parts or "\\" in guest
                        or target.as_posix() != guest or not Path(host).exists()):
                    raise ValueError("Invalid read-only research evidence mount")
                self.mounts.append(Mount(Path(host), guest))
        if edit:
            if not writable_root:
                for rule in rules:
                    path = (workspace / rule).resolve()
                    if not path.is_relative_to(workspace.resolve()):
                        raise ValueError("Invalid agent edit path.")
                    if path.exists() and not matches(rule, protected):
                        self.mounts.append(Mount(path, "/workspace/" + rule, True))
            blocked_dirs = []
            for name in protected:
                directory = (workspace / name).resolve()
                if not directory.is_relative_to(workspace.resolve()):
                    raise ValueError("Invalid protected source path.")
                if directory.is_dir():
                    blocked_dirs.append(directory)
                    self.mounts.append(Mount(directory, "/workspace/" + name))
            for path in workspace.rglob("*"):
                if any(path.is_relative_to(directory) for directory in blocked_dirs):
                    continue
                relative = path.relative_to(workspace).as_posix()
                if path.is_file() and (matches(relative, protected) or (writable_root and not matches(relative, rules))):
                    self.mounts.append(Mount(path, "/workspace/" + relative))
        self.image = agent_image()
        self.image_id = None
        self.deadline = deadline
        self.timeout = timeout

    def execute(self, action, cwd="", *, timeout=None):
        from openrse.runtime.isolation import run_isolated
        command = action.get("command")
        if not isinstance(command, str):
            raise ValueError("Expected a Bash command")
        limit = min(self.deadline - time.monotonic(), self.timeout, timeout or self.timeout)
        if limit <= 0:
            return {"returncode": -1, "output": "", "exception_info": "Delegated task time budget exhausted."}
        command, receipt = _submission_command(command)
        result = run_isolated(["/bin/bash", "--noprofile", "--norc", "-c", command], self.mounts, cwd=cwd or "/workspace",
                              capture_output=True, check=False, gpu=False, image=self.image_id or self.image, timeout=limit)
        self.image_id = result.image_id
        return _check_submission({"returncode": result.returncode, "output": result.stdout + result.stderr,
                                  "exception_info": ""}, receipt)

    def get_template_vars(self, **kwargs):
        return {"cwd": "/workspace", "system": "Linux", **kwargs}

    def serialize(self):
        return {"info": {"config": {"environment_type": "openrse.IsolatedEnvironment", "cwd": "/workspace",
                                     "image": self.image, "image_id": self.image_id, "timeout": self.timeout}}}
