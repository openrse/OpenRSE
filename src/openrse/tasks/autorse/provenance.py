"""Pinned AutoRSE source revision and fingerprints shared by the six public tasks."""

import hashlib
import ast
import os
from pathlib import Path


REVISION = "369a5f019687043d80853f813693019a6ed40841"
SOURCE_LAYOUTS = {"autorse-isolated-v3": "source-v2-", "autorse-isolated-v4": "source-v3-"}


def default_source_protocol(task):
    return "autorse-isolated-v4" if task in {"rankmixer", "onetrans"} else "autorse-isolated-v3"


def requested_source_protocol(task, protocol_id):
    default = default_source_protocol(task)
    if "/" not in protocol_id:  # Portable task template, awaiting data/source fingerprints.
        return default
    version = protocol_id.partition("/")[0]
    if version not in {"autorse-isolated-v3", default}:
        raise ValueError(f"Unexpected {task.upper()} evaluation protocol: {protocol_id}")
    return version


def launcher_definition(path, name):
    """Expose the executable host-owned training invocation to the repository agents."""
    source = path.read_text(encoding="utf-8")
    definition = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
    text = ast.get_source_segment(source, definition)
    return {"file": path.name, "function": name, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "source": text}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_files(root):
    def fail(error):
        raise OSError(
            f"Cannot enumerate frozen task files: {error.filename}"
        ) from error

    root = Path(root)
    result = []
    for directory, dirs, names in os.walk(root, onerror=fail):
        for name in dirs + names:
            item = Path(directory, name)
            if (
                item.is_symlink()
                or getattr(item.lstat(), "st_file_attributes", 0) & 1024
            ):
                raise ValueError(f"Frozen task files cannot contain links: {item}")
        result.extend(Path(directory, name) for name in names)
    return sorted(result)


def input_fingerprint(root):
    digest = hashlib.sha256()
    for path in strict_files(root):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(file_hash(path).encode())
    return digest.hexdigest()


def prepared_source_manifest(data, spec, requirements):
    from openrse.runtime.workspace import SOURCE_PATTERNS
    from .source import PROTECTED

    entries = {
        "hstu": ("train.py", "evaluate.py:recommend", "validation/user_ids.npy"),
        "wukong": ("train.py", "fuxictr/model_zoo/WuKong/src", "validation_data.csv"),
        "rankmixer": ("train.py", "predict.py", "val/{numericals,categoricals}.npy"),
        "intsr": ("main.py", "predict.py", "train_data/dataset/{rec_val,src_val}.pkl"),
        "onetrans": (
            "scripts/train_kuaisar.py",
            "scripts/predict_kuaisar.py",
            "processed/samples_val.parquet[:204800]",
        ),
    }
    train, predict, samples = entries[spec.TASK]
    return dict(
        **({"training_launcher": "torch.distributed.run"} if data.get("source_protocol") == "autorse-isolated-v4" else {}),
        training_mode="retrain",
        training_entry=train,
        inference_entry=predict,
        dependencies=requirements.read_text().splitlines(),
        platform=os.name,
        protected_paths=list(PROTECTED[spec.TASK]),
        default_editable_paths=list(SOURCE_PATTERNS),
        validation_samples=samples,
        seed=2024,
        metric=spec.METRIC,
        external_input=data["input"],
        scorer=f"openrse.tasks.{spec.TASK}.score:score",
    )
