"""Offline config, architecture and syntax preflight (no API calls or training)."""
from pathlib import Path
import ast
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from openrse.config import load_config
from openrse.methods import build_registry
from openrse.tasks.acceptance import preview_task


def main():
    for path in (ROOT / "src").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    registry = build_registry()
    configs = sorted((ROOT / "configs/tasks").glob("*.yaml"))
    for path in configs:
        config = load_config(path)
        preview_task(config) if config.acceptance else registry.selected(config)
    for path in [*(ROOT / "src/openrse/proposal/methods").glob("*recharness*.py"),
                 *(ROOT / "src/openrse/proposal/methods").glob("*virtualmle*.py"),
                 *(ROOT / "src/openrse/evolution/methods").glob("*recharness*.py"),
                 *(ROOT / "src/openrse/evolution/methods").glob("*virtualmle*.py")]:
        text = path.read_text(encoding="utf-8")
        assert 'adapter == "hstu"' not in text
        assert not any('"' + name + '"' in text for name in ("train.py", "model.py", "model.json"))
    print(json.dumps({"syntax": "passed", "task_configs": len(configs),
        "self_contained_registration": "passed", "task_independent_methods": "passed",
        "api_calls": 0, "training_runs": 0}))


if __name__ == "__main__":
    main()
