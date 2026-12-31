"""Small SQLite-backed research state store, independent of model messages."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from openrse.contracts import MemoryRecord, validate_protocol_id


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


class MemoryUpdateConflict(ValueError):
    """An existing update_id was submitted with different effective memory records."""

    def __init__(self, update_id: str, message: str):
        self.update_id = update_id
        super().__init__(message)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _StagedFiles:
    """Keep rollback copies of updater files until the DB transaction commits.

    The journal lives beside the staged SQLite copy under the run directory. A
    successful commit writes the transaction id into the same SQLite transaction
    as the state rows; recovery keeps the new files iff that marker committed.
    """

    def __init__(self, run_dir: Path, directory: Path):
        self.run_dir = Path(run_dir).resolve()
        self.dir = Path(directory)
        self.txn_id = uuid.uuid4().hex
        self.staged: dict[str, Path] = {}
        self.entries: list[dict[str, Any]] = []

    def _key(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.run_dir).as_posix()

    def _target(self, key: str) -> Path:
        value = Path(key)
        target = self.run_dir / value
        if (value.is_absolute() or len(value.parts) < 2 or '..' in value.parts
                or value.parts[0].startswith('.') or target.resolve() != target
                or value.suffix != '.json'):
            raise ValueError("Invalid publication artifact path")
        return target

    def write_json(self, path: Path, value: Any) -> None:
        from openrse.workflow import json_data

        key = self._key(Path(path))
        staged = self.dir / "staged" / hashlib.sha256(key.encode()).hexdigest()
        staged.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(json_data(value), ensure_ascii=False, indent=2, allow_nan=False)
        staged.write_text(text, encoding="utf-8")
        self.staged[key] = staged

    def resolve(self, path: Path) -> Path:
        # Inherited read-only artifacts need not belong to this run.
        if not Path(path).resolve().is_relative_to(self.run_dir):
            return Path(path)
        return self.staged.get(self._key(Path(path)), Path(path))

    def prepare(self) -> None:
        new_dir, old_dir = self.dir / "new", self.dir / "old"
        new_dir.mkdir(parents=True, exist_ok=True)
        old_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for index, (key, staged) in enumerate(sorted(self.staged.items())):
            target = self._target(key)
            new_copy = new_dir / str(index)
            shutil.copyfile(staged, new_copy)
            existed = target.is_file()
            old_copy = old_dir / str(index)
            old_hash = None
            if existed:
                shutil.copyfile(target, old_copy)
                old_hash = _file_sha256(target)
            entries.append({
                "target": key,
                "existed": existed,
                "old": f"old/{index}" if existed else None,
                "old_sha256": old_hash,
                "new": f"new/{index}",
                "new_sha256": _file_sha256(new_copy),
            })
        self.entries = entries
        journal = self.dir / "journal.json"
        temporary = self.dir / "journal.tmp"
        temporary.write_text(_json({"txn_id": self.txn_id, "entries": entries}), encoding="utf-8")
        os.replace(temporary, journal)

    def apply(self) -> None:
        for entry in self.entries:
            target = self._target(entry["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self.dir / entry["new"], target)

    def recover(self, committed: bool) -> None:
        # Validate the entire journal before modifying any live file. Only restore
        # a snapshot over the exact version this transaction put in its place.
        operations = []
        for index, entry in enumerate(self.entries):
            target = self._target(entry["target"])
            if type(entry["existed"]) is not bool:
                raise ValueError("Invalid staged publication entry")
            current = _file_sha256(target) if target.is_file() else None
            previous = entry["old_sha256"] if entry["existed"] else None
            following = entry["new_sha256"]
            wanted = following if committed else previous
            if current == wanted:
                continue
            if current not in (previous, following):
                raise ValueError(f"Publication artifact changed during recovery: {target}")
            source = None
            if wanted is not None:
                source = self.dir / ("new" if committed else "old") / str(index)
                if (source.resolve() != source or not source.is_file()
                        or _file_sha256(source) != wanted):
                    raise ValueError(f"Missing or inconsistent staged artifact: {target}")
            operations.append((source, target))
        for source, target in operations:
            if source is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)


class RunStore:
    """Persist control state and evidence; large artifacts live beside this database.

    A controller must hold ``locked()`` for its entire run. Readers opened with
    ``create=False`` use SQLite read-only mode and never acquire that write lock.
    """

    def __init__(self, run_dir: Path, create: bool = True):
        self.run_dir = Path(run_dir).resolve()
        self.read_only = not create
        self._lock_file = None
        if create:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "state.sqlite"
        if create:
            self.connection = sqlite3.connect(self.path, timeout=5)
            self.connection.execute("PRAGMA journal_mode=WAL")
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if version > 1:
                raise ValueError("Unsupported run database version")
            self.connection.execute("PRAGMA user_version=1")
            with self.connection:
                self.connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS state (
                        key TEXT PRIMARY KEY, value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS events (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memory_updates (
                        update_id TEXT PRIMARY KEY, version INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memories (
                        memory_id TEXT PRIMARY KEY, update_id TEXT NOT NULL,
                        record TEXT NOT NULL
                    );
                    """
                )
        else:
            self.connection = sqlite3.connect(
                self.path.as_uri() + "?mode=ro", uri=True, timeout=5
            )
        self.connection.row_factory = sqlite3.Row
        self._active_stage: _StagedFiles | None = None
        if create and (self.get("_publication_txn") is not None
                       or any(self.run_dir.glob(".update-*/journal.json"))):
            try:
                with self.locked():
                    self._recover_staged_updates()
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _writeable(self) -> None:
        if self.read_only:
            raise RuntimeError("This RunStore is read-only")

    def get(self, key: str, default: Any = None) -> Any:
        row = self.connection.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def _set(self, key: str, value: Any) -> None:
        self.connection.execute(
            "INSERT INTO state(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, _json(value)),
        )

    def set(self, key: str, value: Any) -> None:
        self._writeable()
        with self.connection:
            self._set(key, value)

    def handoff_plan(self, round_id: str, experiment_id: str, plan: dict) -> None:
        """Commit the active experiment and its immutable plan together."""
        from openrse.contracts import ExperimentPlan

        self._writeable()
        active_key, plan_key = f"round:{round_id}:active_plan", f"execution_plan:{experiment_id}"
        with self.connection:
            original = self.get(plan_key)
            if self.get(active_key, experiment_id) != experiment_id or (
                original is not None and ExperimentPlan.model_validate(original).model_dump(mode="json") != plan
            ):
                raise ValueError("Round already has a different plan handoff.")
            if original is None:
                self._set(plan_key, plan)
            self._set(active_key, experiment_id)

    def finish_run(self, summary: dict[str, Any]) -> None:
        self._writeable()
        with self.connection:
            self._set("summary", summary)
            self._set("status", summary["controller_status"])

    def put_once(self, key: str, value: Any) -> bool:
        self._writeable()
        with self.connection:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO state(key,value) VALUES (?,?)", (key, _json(value))
            )
            return cursor.rowcount == 1

    def _event(self, kind: str, details: dict[str, Any]) -> None:
        self.connection.execute(
            "INSERT INTO events(timestamp,kind,details) VALUES (?,?,?)",
            (time.time(), kind, _json(details)),
        )

    def add_event(self, kind: str, details: dict[str, Any]) -> None:
        self._writeable()
        with self.connection:
            self._event(kind, details)

    def checkpoint(self, key, value, round_id, name, details):
        self._writeable()
        with self.connection:
            self._set(key, value)
            self._event("step", {"round_id": round_id, "step": name,
                                 "status": value["status"], "details": details})

    def record_step(
        self, round_id: str, step: str, status: str, details: dict[str, Any] | None = None
    ) -> None:
        self.add_event(
            "step", {"round_id": round_id, "step": step, "status": status, "details": details or {}}
        )

    def events(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM events ORDER BY sequence").fetchall()
        return [
            {"sequence": row["sequence"], "timestamp": row["timestamp"],
             "kind": row["kind"], "details": json.loads(row["details"])}
            for row in rows
        ]

    def _effective_memory_records(self, update_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT record FROM memories WHERE update_id=? ORDER BY rowid", (update_id,)
        ).fetchall()
        return [json.loads(row["record"]) for row in rows]

    @staticmethod
    def _normalize_memory_records(update_id: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized = []
        for index, record in enumerate(records):
            memory_id = record.get("memory_id") or f"{update_id}:{index}"
            normalized.append(dict(record, memory_id=memory_id))
        return normalized

    @staticmethod
    def _same_memory_records(existing: list[dict[str, Any]], requested: list[dict[str, Any]]) -> bool:
        if len(existing) != len(requested):
            return False
        return sorted(existing, key=lambda row: str(row.get("memory_id"))) == sorted(
            requested, key=lambda row: str(row.get("memory_id"))
        )

    def apply_memory(self, update_id: str, records: list[dict[str, Any]]) -> bool:
        """Apply an evolution update once, atomically with its version and records.

        Reapplying the same update_id with identical effective records is a no-op.
        The same update_id with different records raises MemoryUpdateConflict and
        leaves the effective memory untouched. A conflicting memory ID in a new
        update is an error; the entire new update is rolled back.
        """
        self._writeable()
        if not update_id:
            raise ValueError("update_id must not be empty")
        normalized = self._normalize_memory_records(update_id, records)
        with self.connection:
            existing = self.connection.execute(
                "SELECT version FROM memory_updates WHERE update_id=?", (update_id,)
            ).fetchone()
            if existing:
                effective = self._effective_memory_records(update_id)
                if not self._same_memory_records(effective, normalized):
                    raise MemoryUpdateConflict(
                        update_id,
                        f"update_id conflict for {update_id!r}: requested records differ from "
                        f"effective memory applied at version {existing['version']}; "
                        "keeping the original memory and publication",
                    )
                return False
            version = self.get("memory_version", 0) + 1
            self.connection.execute(
                "INSERT INTO memory_updates(update_id,version) VALUES (?,?)", (update_id, version)
            )
            for stored in normalized:
                self.connection.execute(
                    "INSERT INTO memories(memory_id,update_id,record) VALUES (?,?,?)",
                    (stored["memory_id"], update_id, _json(stored)),
                )
            self._set("memory_version", version)
            self._event("memory_updated", {"update_id": update_id, "version": version,
                                           "record_count": len(records)})
        return True

    def memories(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT record FROM memories ORDER BY rowid").fetchall()
        return [json.loads(row["record"]) for row in rows]

    def update_champion(
        self, result: dict[str, Any], direction: str, metric: str, protocol_id: str, *, min_gain: float = 0.0
    ) -> bool:
        """Promote only successful, checked and comparable measured candidates."""
        self._writeable()
        if direction not in {"minimize", "maximize", "min", "max"}:
            raise ValueError("Metric direction must be minimize or maximize")
        if isinstance(min_gain, bool) or not isinstance(min_gain, (int, float)) or not math.isfinite(min_gain) or min_gain < 0:
            raise ValueError("Promotion margin must be finite and nonnegative")
        if (result.get("status") != "success" or result.get("checks_passed") is not True
                or result.get("kind") not in {"baseline", "formal"}
                or result.get("protocol_id") != protocol_id):
            return False
        value = result.get("metrics", {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
        with self.connection:
            previous = self.get("champion")
            if previous is not None:
                if previous.get("protocol_id") != protocol_id:
                    return False
                old = previous.get("metrics", {}).get(metric)
                if (isinstance(old, bool) or not isinstance(old, (int, float))
                        or not math.isfinite(old)):
                    raise ValueError("Stored Champion has an invalid primary metric")
                if min_gain == 0:
                    better = value < old if direction in {"minimize", "min"} else value > old
                else:
                    gain = old - value if direction in {"minimize", "min"} else value - old
                    better = gain > min_gain
                if not better:
                    return False
            self._set("champion", result)
            self._event("champion_updated", {"experiment_id": result.get("experiment_id"),
                                             "metric": metric, "value": value})
        return True

    def snapshot(self) -> dict[str, Any]:
        state = {row["key"]: json.loads(row["value"])
                 for row in self.connection.execute("SELECT key,value FROM state ORDER BY key")}
        return {"state": state, "events": self.events(), "memories": self.memories()}

    def stage_artifact(self, path: Path, value: Any) -> None:
        """Write a capability artifact now, or into the active staged publication."""
        if self._active_stage is None:
            from openrse.workflow import write_json

            write_json(Path(path), value)
        else:
            self._active_stage.write_json(Path(path), value)

    def resolve_artifact_path(self, path: Path) -> Path:
        """Resolve a staged artifact path for validation and digesting."""
        if self._active_stage is None:
            return Path(path)
        return self._active_stage.resolve(Path(path))

    def _recover_staged_updates(self) -> None:
        marker = self.get("_publication_txn")
        for directory in sorted(self.run_dir.glob(".update-*")):
            journal_path = directory / "journal.json"
            if not journal_path.is_file():
                continue
            if directory.is_symlink() or journal_path.is_symlink():
                raise ValueError("Invalid publication journal path")
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            txn_id, entries = journal["txn_id"], journal["entries"]
            if not isinstance(txn_id, str) or not txn_id or not isinstance(entries, list):
                raise ValueError("Invalid publication journal")
            staging = _StagedFiles(self.run_dir, directory)
            staging.entries = entries
            staging.recover(committed=marker == txn_id)
            shutil.rmtree(directory)
        if marker is not None:
            # A committed transaction was recovered or was already cleaned up.
            with self.connection:
                self.connection.execute("DELETE FROM state WHERE key=?", ("_publication_txn",))

    def _commit_staged_updates(self, staged: RunStore, before: dict[str, int], txn_id: str) -> None:
        append_tables = {"events": "timestamp,kind,details",
                         "memories": "memory_id,update_id,record",
                         "memory_updates": "update_id,version"}
        db = staged.connection
        with self.connection:
            rows = db.execute("SELECT state.key,state.value FROM state JOIN changed_keys USING(key)")
            self.connection.executemany(
                "INSERT INTO state VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                rows)
            for table, columns in append_tables.items():
                rows = db.execute(f"SELECT {columns} FROM {table} WHERE rowid>? ORDER BY rowid",
                                  (before[table],))
                placeholders = ",".join("?" for _ in columns.split(","))
                self.connection.executemany(
                    f"INSERT INTO {table}({columns}) VALUES({placeholders})", rows)
            self._set("_publication_txn", txn_id)

    @contextmanager
    def stage_updates(self):
        """Publish updater state and artifact files consistently on one commit.

        Artifacts are staged under the run directory, backed up, and only then
        moved into place before the SQLite transaction records the transaction
        marker. Conflicts and commit failures restore the previous files; restart
        recovery completes or rolls back an interrupted boundary.
        """
        self._writeable()
        directory = Path(tempfile.mkdtemp(dir=self.run_dir, prefix=".update-"))
        staged = RunStore(directory)
        staging = _StagedFiles(self.run_dir, directory)
        keep_journal = False
        try:
            self.connection.backup(staged.connection)
            staged.run_dir, staged.path = self.run_dir, self.path
            db = staged.connection
            db.executescript("""
                CREATE TEMP TABLE changed_keys(key TEXT PRIMARY KEY);
                CREATE TEMP TRIGGER track_insert AFTER INSERT ON state
                BEGIN INSERT OR IGNORE INTO changed_keys VALUES(NEW.key); END;
                CREATE TEMP TRIGGER track_update AFTER UPDATE ON state
                BEGIN REPLACE INTO changed_keys VALUES(NEW.key); END;
            """)
            append_tables = {"events": "timestamp,kind,details",
                             "memories": "memory_id,update_id,record",
                             "memory_updates": "update_id,version"}
            before = {name: db.execute(f"SELECT COALESCE(MAX(rowid),0) FROM {name}").fetchone()[0]
                      for name in append_tables}
            from openrse.workflow import _staged_writer

            self._active_stage = staging
            staged._active_stage = staging
            writer_token = _staged_writer.set(staging)
            try:
                try:
                    yield staged
                except MemoryUpdateConflict as exc:
                    self.add_event("memory_update_conflict", {
                        "update_id": exc.update_id,
                        "error": str(exc),
                    })
                    raise
                staging.prepare()
                keep_journal = True
                try:
                    staging.apply()
                    self._commit_staged_updates(staged, before, staging.txn_id)
                except BaseException:
                    # If either the commit status or rollback is uncertain, retain
                    # the journal and old copies for the next exclusive opener.
                    staging.recover(committed=self.get("_publication_txn") == staging.txn_id)
                    keep_journal = False
                    raise
                keep_journal = False
            finally:
                _staged_writer.reset(writer_token)
                self._active_stage = None
                staged._active_stage = None
        finally:
            staged.close()
            if not keep_journal:
                shutil.rmtree(directory)
                if self.get("_publication_txn") == staging.txn_id:
                    with self.connection:
                        self.connection.execute("DELETE FROM state WHERE key=?", ("_publication_txn",))

    @contextmanager
    def locked(self) -> Iterator[RunStore]:
        """Acquire an OS-backed exclusive controller lock without stale-file guessing."""
        self._writeable()
        if self._lock_file is not None:
            raise RuntimeError("The run is already locked by this controller")
        handle = (self.run_dir / ".lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("Another controller is already running in this run directory") from exc
        self._lock_file = handle
        try:
            yield self
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_file = None
                handle.close()

    run_lock = locked


def read_memory(path, task, protocol):
    try:
        with RunStore(path, create=False) as source:
            config = source.get("config")
            prior = config.get("scenario") if isinstance(config, dict) else None
            if not isinstance(prior, dict):
                raise ValueError("memory_source journal lacks its task configuration")
            if source.get("status") != "completed" or prior.get("task_id") != task:
                raise ValueError("memory_source must be a completed run for the same task")
            validate_protocol_id(prior.get("protocol_id"), protocol, "memory_source")
            records = [MemoryRecord.model_validate(row) for row in source.memories()]
    except (sqlite3.Error, OSError) as exc:
        raise ValueError(f"Unreadable memory_source journal: {path}") from exc
    return prior["protocol_id"], [record for record in records if record.task_id == task and record.status != "retracted"]
