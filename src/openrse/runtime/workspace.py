"""Source workspaces, content identities and reproducible runtime metadata."""

from __future__ import annotations
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys


EXCLUDED_DIRECTORIES = {
    ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv",
    "outputs", "artifacts", "working", "runs",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
SOURCE_SUFFIXES = (".py", ".json", ".yaml", ".yml")
SOURCE_PATTERNS = tuple(f"*{suffix}" for suffix in SOURCE_SUFFIXES)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_python_bytecode(workspace: Path) -> list[str]:
    """Remove import caches only after validating the complete candidate tree."""
    root = Path(workspace).absolute()

    def checked(path: Path):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError(f"Workspace cannot contain links or reparse points: {path}")
        return info

    for path in (root, *root.parents):
        checked(path)
    if not stat.S_ISDIR(checked(root).st_mode):
        raise ValueError("Workspace must be an existing directory")
    resolved_root = root.resolve(strict=True)

    def fail(error):
        raise OSError(f"Cannot enumerate candidate workspace: {error.filename}") from error

    caches = []
    for directory, directories, names in os.walk(root, followlinks=False, onerror=fail):
        for name in sorted(directories + names):
            path = Path(directory, name)
            info = checked(path)
            if not path.resolve(strict=True).is_relative_to(resolved_root):
                raise ValueError(f"Workspace file escapes candidate root: {path}")
            if (path.parent.name == "__pycache__" and path.suffix == ".pyc"
                    and stat.S_ISREG(info.st_mode)):
                caches.append(path)

    removed = []
    for path in sorted(caches):
        # Validate again at deletion, including parents that could have changed
        # since enumeration. Never follow a link while cleaning a cache.
        for ancestor in (path, *path.parents):
            checked(ancestor)
        if (not path.resolve(strict=True).is_relative_to(resolved_root)
                or not stat.S_ISREG(checked(path).st_mode)):
            raise ValueError(f"Import cache is no longer a regular workspace file: {path}")
        path.unlink()
        removed.append(path.relative_to(root).as_posix())
    return removed


def _ignored(directory: str, names: list[str]) -> set[str]:
    return {name for name in names
            if name in EXCLUDED_DIRECTORIES or Path(name).suffix in EXCLUDED_SUFFIXES}


def copy_workspace(source: Path, target: Path) -> Path:
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_dir():
        raise ValueError("Workspace source must be an existing directory")
    if source == target or source in target.parents:
        raise ValueError("Workspace target must not be inside its source")
    if target.exists():
        raise FileExistsError(f"Workspace target already exists: {target}")
    # Reject links rather than follow a source tree into unrelated directories.
    for path in source.rglob("*"):
        if any(part in EXCLUDED_DIRECTORIES for part in path.relative_to(source).parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Workspace source contains a symbolic link: {path}")
    shutil.copytree(source, target, ignore=_ignored)
    return target


def source_digest(workspace: Path) -> str:
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise ValueError("Workspace must be an existing directory")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIRECTORIES for part in relative.parts) or path.suffix in EXCLUDED_SUFFIXES:
            continue
        if path.is_symlink():
            raise ValueError(f"Workspace source contains a symbolic link: {path}")
        if path.is_file():
            name = relative.as_posix().encode("utf-8")
            content = path.read_bytes()
            digest.update(len(name).to_bytes(8, "big"))
            digest.update(name)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    return digest.hexdigest()


def runtime_manifest():
    packages = {}
    for name in ("openrse", "mini-swe-agent", "litellm", "pydantic", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    root = Path(__file__).resolve().parents[1]
    git = None
    if (root.parent.parent / ".git").exists():
        try:
            git = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    source = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".html"}):
        source.update(path.relative_to(root).as_posix().encode() + b"\0")
        source.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "packages": packages,
        "git": git,
        "source_sha256": source.hexdigest(),
        "prompts": {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "prompts").rglob("*.md"))
        },
    }
