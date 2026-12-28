"""Small stdlib-only helpers loaded by absolute path by isolated CPU observers."""
import json
from copy import deepcopy
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import sys


def observer_environment(*, gpu=False, device=None):
    """The public execution environment shared by self-checks and final observations."""
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PATHEXT",
               "HOME", "USERPROFILE", "TEMP", "TMP", "TMPDIR", "LD_LIBRARY_PATH",
               "CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LANG", "LC_ALL",
               "PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    if not gpu:
        if device is not None:
            raise ValueError("A GPU device was requested for a CPU-only observer")
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif device is not None:
        match = re.fullmatch(r"gpu:(0|[1-9][0-9]*)", device) if isinstance(device, str) else None
        if not match or int(match.group(1)) > 63:
            raise ValueError("GPU device must use the gpu:N form")
        env["CUDA_VISIBLE_DEVICES"] = match.group(1)
    return env


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def within(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Check path escapes its declared directory")
    return path


def temporary_directory():
    return tempfile.TemporaryDirectory(prefix="openrse-check-")


def comparison_packet(packet, role="candidate"):
    """Swap measured subject, never the frozen candidate target, for a contrastive check."""
    if role not in {"candidate", "parent_control"}:
        raise ValueError("Unknown observation control role")
    current = deepcopy(packet)
    current.setdefault("frozen_target_execution", deepcopy(packet.get("candidate_execution", {})))
    current["control_role"] = role
    if role == "parent_control":
        for candidate, parent in (("candidate_source", "parent_source"),
                                  ("candidate_artifacts", "parent_artifacts"),
                                  ("candidate_artifact_files", "parent_artifact_files"),
                                  ("candidate_execution", "parent_execution")):
            if parent in packet:
                current[candidate] = deepcopy(packet[parent])
        for field in ("requested_execution", "observed_execution", "command_logs", "source_sha256"):
            if field in packet:
                current[field]["candidate"] = deepcopy(packet[field].get("parent", {}))
    return current


def execution_record(result, *, name="measurement", negative_control=False,
                     expected_returncode=0, expected_exception=None):
    """Attach a process outcome without turning a failed measurement into success."""
    error = isinstance(result, BaseException)
    return {"name": name, "role": "negative_control" if negative_control else "measurement",
            "completed": not isinstance(result, subprocess.TimeoutExpired),
            "returncode": None if error else result.returncode,
            "timed_out": isinstance(result, subprocess.TimeoutExpired),
            "exception_type": type(result).__name__ if error else None,
            "expected_returncode": expected_returncode, "expected_exception": expected_exception}


def observer_executions(observations, executions=()):
    """Normalize operational outcomes for both the self-test CLI and controller."""
    records = [dict(record) for record in executions]
    legacy = observations.get("dynamic_status")
    if not records and isinstance(legacy, dict):
        for label in ("candidate", "parent"):
            if label + "_rc" in legacy or label + "_timeout" in legacy:
                code = legacy.get(label + "_rc")
                records.append({"name": label, "returncode": code, "completed": code is not None,
                                "timed_out": bool(legacy.get(label + "_timeout", False))})
    issues = []
    for record in records:
        expected_code = record.get("expected_returncode", 0)
        expected_exception = record.get("expected_exception")
        if record.get("role", "measurement") != "negative_control" and (expected_code != 0 or expected_exception):
            issues.append("error")
        elif record.get("timed_out", False):
            issues.append("error")
        elif not record.get("completed", True):
            issues.append("unavailable")
        elif record.get("returncode") is not None and record["returncode"] != expected_code:
            issues.append("error")
        elif record.get("exception_type") != expected_exception:
            issues.append("error")
    return ("error" if "error" in issues else "unavailable" if "unavailable" in issues else None), records


def command_log(packet, role="candidate", stage="training"):
    """Resolve the same explicit log snapshot in self-checks and final checks."""
    entry = packet.get("command_logs", {}).get(role, {}).get(stage, {})
    if entry.get("status") != "available":
        raise FileNotFoundError(entry.get("reason", f"{role}.{stage} command log unavailable"))
    path = Path(entry["path"])
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Command log snapshot differs from its bound SHA-256")
    return path


def run_cpu(argv, *, cwd, timeout=30):
    """Bound a synthetic CPU command and its cleanup; never launch training here."""
    env = observer_environment()
    child = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             start_new_session=os.name == "posix")
    try:
        out, err = child.communicate(timeout=min(120, timeout))
        return subprocess.CompletedProcess(argv, child.returncode, out, err)
    except BaseException:
        try:
            if os.name == "posix":
                os.killpg(child.pid, signal.SIGKILL)
            else:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                child.kill()
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            def close():
                for pipe in (child.stdout, child.stderr):
                    if pipe:
                        pipe.close()
            threading.Thread(target=close, daemon=True).start()
        raise


def main():
    """Run a generated checker against its packet in the final observer environment."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--check", required=True)
    parser.add_argument("packet")
    parser.add_argument("--name")
    parser.add_argument("--shared-directory")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--control", choices=("candidate", "parent_control"), default="candidate")
    args = parser.parse_args()
    packet = read_json(args.packet)
    if args.name and "inputs" in packet:
        packet = packet["inputs"][args.name]
    elif "input" in packet and "observation" not in packet:
        packet = packet["input"]
    if args.shared_directory:
        packet["shared_directory"] = str(Path(args.shared_directory).resolve())
    packet = comparison_packet(packet, args.control)
    with temporary_directory() as directory:
        path = Path(directory) / "input.json"
        path.write_text(json.dumps(packet), encoding="utf-8")
        result = run_cpu([sys.executable, "-I", "-B", str(Path(args.check).resolve()), str(path)],
                         cwd=Path.cwd(), timeout=args.timeout)
    stdout = result.stdout
    if result.returncode == 0:
        try:
            measured = json.loads(stdout)
            issue, records = observer_executions(measured.get("observations", {}), measured.get("executions", []))
            if issue:
                measured.update(status=issue, passed=None, executions=records)
                stdout = json.dumps(measured) + "\n"
        except (ValueError, TypeError, AttributeError):
            pass  # The caller retains the original invalid response for diagnosis.
    print(stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
