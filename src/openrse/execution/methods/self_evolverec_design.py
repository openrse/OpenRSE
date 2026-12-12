"""Freeze diagnostics before formal scoring without changing training or its checks."""
import difflib
from typing import Literal
from pydantic import Field, create_model, model_validator

from openrse.contracts import Contract
from openrse.execution.interfaces import EvaluationInput
from openrse.execution.methods.evaluation import FixedProtocolEvaluationMethod
from openrse.runtime.workspace import source_digest
from openrse.evolution.methods.self_evolverec import digest, inherited_diagnostics, publish, read, record_key, options, validate_input
from openrse.proposal.methods.self_evolverec_literature import Search, retrieve
from openrse.proposal.methods.self_evolverec import source_text, cited_type
from .self_evolverec_metrics import SIGNALS, program, seed_metrics


def validate_design(config, leaves):
    validate_input(config, leaves)
    if "generate_proposals.self_evolverec_proposal" not in leaves:
        raise ValueError("Diagnostic design needs the development report and a scoped edit")


class Scan(Search):
    execution_change: str = Field(min_length=12, max_length=800)
    diagnostic_gap: str = Field(min_length=12, max_length=800)

    @model_validator(mode="before")
    @classmethod
    def single_hunk_response(cls, value):
        if isinstance(value, dict) and "hunk" in value:
            if "hunks" in value:
                raise ValueError("Supply hunks or the legacy hunk, not both")
            value = value.copy()
            value["hunks"] = [value.pop("hunk")]
        return value


class Metric(Contract):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,49}$")
    expression: str = Field(min_length=2, max_length=240)
    reduction: Literal["mean", "median", "std", "negative_share"]
    group: Literal["all", "length_band", "popularity_band", "target_category"]
    question: str = Field(min_length=8, max_length=400)


class DiagnosticPlan(Contract):
    rationale: str = Field(min_length=12, max_length=800)
    metrics: list[Metric] = Field(min_length=1, max_length=3)


def changed_hunks(services, scenario, parent, candidate):
    hunks = {}
    # Use each side's own allowlist. This includes added and deleted editable files.
    before = services.adapter.editable_files(scenario, parent)
    after = services.adapter.editable_files(scenario, candidate)
    for name in sorted(before.keys() | after.keys()):
        left = before[name].read_bytes().decode("utf-8").splitlines(True) if name in before else []
        right = after[name].read_bytes().decode("utf-8").splitlines(True) if name in after else []
        changes = difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        if not changes and (name not in before or name not in after):
            changes = [("insert" if name in after else "delete", 0, 0, 0, 0)]
        for op, a, b, c, d in changes:
            if op == "equal":
                continue
            old, new = "".join(left[a:b]), "".join(right[c:d])
            hunks[f"h{len(hunks) + 1}"] = {
                "file": name, "op": op, "parent_line": a + 1, "candidate_line": c + 1,
                "parent_lines": b - a, "candidate_lines": d - c,
                "before": old[:1400], "after": new[:1400],
                "truncated": len(old) > 1400 or len(new) > 1400,
                "diff_digest": digest([name, op, a, c, old, new]),
            }
    return hunks


def scoped_scan(decision, hunks, limit):
    planned = decision.get("edit_files", [decision.get("edit_file")])
    if ("edit_file" in decision and "edit_files" in decision
            or not isinstance(planned, list) or not 1 <= len(planned) <= limit
            or any(not isinstance(n, str) for n in planned) or len(set(planned)) != len(planned)):
        raise ValueError("Invalid planned file list")
    missing = set(planned) - {v["file"] for v in hunks.values()}
    if missing:
        raise ValueError("Candidate did not edit planned files: " + ", ".join(sorted(missing)))

    @model_validator(mode="after")
    def check_links(self):
        if len(set(self.hunks)) != len(self.hunks):
            raise ValueError("Cite each changed hunk only once")
        covered = {hunks[key]["file"] for key in self.hunks}
        if self.alignment == "aligned" and not set(planned) <= covered:
            raise ValueError("An aligned scan needs evidence from each planned file")
        return self

    schema = create_model("SourceScan", __base__=Scan,
        __validators__={"check_links": check_links},
        hunks=(list[Literal[tuple(hunks)]], Field(min_length=1, max_length=len(hunks))),
        alignment=(Literal["aligned", "unresolved"], ...))
    return planned, schema


def design_tool(services, request):
    ctx, plan = request.ctx, request.plan
    settings, store = options(services), services.store
    directory_path = request.directory / "self_evolverec"
    path = directory_path / "tool.json"
    version = source_digest(request.workspace)
    source = None
    if plan.kind != 'baseline':
        _, old, _, _, source = inherited_diagnostics(store, ctx, plan.parent_id)
    if store.get(record_key(store, path)):
        saved = read(store, path)
        if (saved["model"] != version or saved["experiment"] != plan.experiment_id
                or saved["diagnosis_source"] != source):
            raise ValueError("Frozen diagnostic bound to another implementation")
        if (directory_path / "diagnostics.py").read_text() != program(saved["metrics"]):
            raise ValueError("Frozen diagnostic source changed")
        return

    if plan.kind == "baseline":
        metrics = seed_metrics(bool(settings.metadata))
        tool = {"metrics": metrics, "added": [m["name"] for m in metrics], "parent_tool": None}
    else:
        base = ctx.run_dir / "rounds" / ctx.round_id
        dev = read(store, base / "development.json")
        if dev["feedback"]["diagnosis_source"] != source:
            raise ValueError("Planning and diagnostic design must use the same published parent")
        hunks = changed_hunks(services, ctx.scenario, ctx.champion.artifacts.workspace, request.workspace)
        if plan.proposal.model_dump(mode="json") != dev["proposal"]:
            raise ValueError("Candidate altered the feedback proposal")
        planned, scan_type = scoped_scan(dev["decision"], hunks, settings.max_planned_files)
        scan = services.reasoner.complete("ser_diagnostic_scan", {
            "development": dev["decision"], "feedback": dev["feedback"],
            "changes": hunks, "candidate_code": source_text(services, ctx.scenario, request.workspace),
            "inherited_metrics": old["metrics"], "available_signals": SIGNALS,
            "instructions": "Review all changes and list distinct hunk IDs in hunks. Trace the computation "
                "across files, including supporting edits outside the planned files. An aligned "
                "judgment must cite evidence from every planned file. If excerpts or evidence "
                "do not establish the link, mark unresolved. Explain the computation and propose a "
                "literature search for a missing diagnostic of that behavior or the SIM concern.",
        }, scan_type)
        linked = [dict(id=key, **hunks[key]) for key in scan.hunks]
        retrieved = retrieve(scan, settings.online_retrieval)
        payload = {
            "blueprint": scan.model_dump(), "linked_hunks": linked,
            "feedback": dev["feedback"], "literature": retrieved, "previous_metrics": old["metrics"],
            "signals": SIGNALS, "categories_available": bool(settings.metadata),
            "instructions": "Add 1–3 original measurable probes to test the code change or quantify "
                "the unresolved SIM concern. Explain the connection and cite a retrieved URL. "
                "Use only named signals, small constants, +, -, *, abs(x), min(a,b), max(a,b), "
                "ratio(a,b)=a/max(abs(b),1e-8). No duplicated computation, constant or trivial relabeling. "
                "target_category requires aligned metadata. Apply identical measures to both models.",
        }
        for attempt in range(2):
            design = services.reasoner.complete("ser_diagnostic_design", payload, cited_type(DiagnosticPlan, retrieved))
            added = [m.model_dump() for m in design.metrics]
            metrics = [*old["metrics"], *added]
            try:
                if not settings.metadata and any(m["group"] == "target_category" for m in added):
                    raise ValueError("Category metadata is unavailable")
                program(metrics)
                break
            except (ValueError, SyntaxError) as exc:
                if attempt:
                    raise
                payload.update(rejected=added, correction=str(exc)[:300])
        tool = dict(metrics=metrics, added=[m["name"] for m in added], parent_tool=digest(old),
                    development=digest(dev), scan=scan.model_dump(), retrieval=retrieved,
                    design=design.model_dump(), linked_hunks=linked, planned_files=planned,
                    scanned_files=sorted({h["file"] for h in hunks.values()}))
    tool.update(model=version, experiment=plan.experiment_id, diagnosis_source=source)
    directory_path.mkdir(parents=True, exist_ok=True)
    (directory_path / "diagnostics.py").write_text(program(tool["metrics"]), encoding="utf-8")
    publish(store, path, tool)


class DiagnosticEvaluation(FixedProtocolEvaluationMethod):
    """Use the bound reasoning harness. All formal scoring remains in the stock method."""

    def __call__(self, request: EvaluationInput) -> dict[str, float]:
        design_tool(self.services, request)
        return super().__call__(request)
