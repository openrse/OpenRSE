"""Check source syntax and resolve the public task configurations offline."""

import ast
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # Run against the checkout, including when Python has another copy installed.
    sys.path.insert(0, str(ROOT / "src"))

    from openrse.config import load_config
    from openrse.methods import build_registry
    from openrse.tasks import BUILTIN_TEMPLATES
    from openrse.tasks.acceptance import preview_task
    from openrse.tasks.autorse.prepare import load_task_template

    sources = sorted((ROOT / "src").rglob("*.py"))
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))

    builtin_plans = [preview_task(load_task_template(ROOT, name, preview=True)) for name in BUILTIN_TEMPLATES]
    assigned = {method for plan in builtin_plans for method in plan["assigned_methods"]}
    builtin_names = set(BUILTIN_TEMPLATES.values())
    registry = build_registry()
    extra_configs = sorted(
        path for path in (ROOT / "configs" / "tasks").glob("*.yaml") if path.name not in builtin_names
    )
    for path in extra_configs:
        config = load_config(path)
        if config.acceptance:
            preview_task(config)
        else:
            registry.selected(config)

    print(f"Python syntax passed for {len(sources)} files.")
    print(f"Built-in task configuration and method checks passed ({len(builtin_plans)} tasks, {len(assigned)} instances).")
    print(f"Additional task configurations passed ({len(extra_configs)}).")


if __name__ == "__main__":
    main()
