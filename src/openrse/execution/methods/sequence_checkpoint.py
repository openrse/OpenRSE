"""Configuration and local CPU worker interface for sequence checkpoint diagnostics."""
import json
import subprocess
import tempfile
from pathlib import Path

from pydantic import Field

from openrse.contracts import Contract
from openrse.execution.check_runner import observer_environment

SYMBOL = r"^[A-Za-z]\w*:[A-Za-z]\w*$"


class CheckpointOptions(Contract):
    model_factory: str = Field(pattern=SYMBOL)
    pad_batch: str = Field(pattern=SYMBOL)


def run_observer(services, request, payload, settings, dest, mode):
    scenario = request.ctx.scenario
    if scenario.executor != "local":
        raise ValueError("The sequence observer requires a local task interpreter")
    payload = {**payload, "mode": mode, "model_factory": settings.model_factory,
               "pad_batch": settings.pad_batch}
    worker = Path(__file__).with_name("sequence_observer.py")
    ledger = getattr(services.runner, "ledger", None)
    timeout = min(300, scenario.command_timeout)
    if ledger:
        ledger.check()
        timeout = min(timeout, ledger.remaining_seconds())
    log = request.artifacts.parent / (mode + "-observer.log")
    with tempfile.TemporaryDirectory() as tmp, log.open("w") as stdout:
        subprocess.run([scenario.python, "-I", "-B", str(worker), str(dest)],
                       input=json.dumps(payload), text=True, stdout=stdout, stderr=stdout,
                       cwd=tmp, env=observer_environment(), timeout=timeout, check=True)
