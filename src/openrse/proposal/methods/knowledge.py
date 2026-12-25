"""Knowledge providers and the task-diagnosis method's evidence policy."""

from __future__ import annotations
from collections.abc import Sequence
from typing import Protocol
import hashlib
import json
from openrse.contracts import KnowledgeBundle, KnowledgeSource, ResearchFeedback, ReasoningHandoff
from openrse.methods import MethodServices
from openrse.proposal.interfaces import KnowledgeInput, TaskDiagnosis, complete, diagnosis_response


def read_knowledge(path):
    if path.suffix.lower() not in (".md", ".txt"):
        raise ValueError("PaperRetrieval supports local .md/.txt only")
    try:
        raw = path.read_bytes()
        if not raw.decode("utf-8").strip():
            raise ValueError(f"Empty knowledge source: {path}")
        return raw
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Missing knowledge source or unreadable UTF-8 text: {path}") from exc


class KnowledgeProvider(Protocol):
    """An independently selectable source of research evidence."""

    def retrieve(self, request: KnowledgeInput) -> KnowledgeBundle: ...


class PaperRetrieval:
    """Read supplied local Markdown/text; PDF and remote retrieval are pending."""

    def __init__(self, services: MethodServices):
        pass

    def retrieve(self, request: KnowledgeInput) -> KnowledgeBundle:
        sources = []
        for path in request.ctx.scenario.knowledge_paths:
            raw = read_knowledge(path)
            sources.append(KnowledgeSource(
                source=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                excerpt=raw.decode("utf-8")[:4000],
                conditions="User-supplied background; applicability must be checked against the current task.",
            ))
        return KnowledgeBundle(sources=sources)

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        return self.retrieve(request)


class TaskDiagnostics:
    """Expose measured metrics and bounded evidence from the actual parent source."""

    def __init__(self, services: MethodServices):
        self.adapter = services.adapter
        self.reasoner = services.reasoner

    def retrieve(self, request: KnowledgeInput) -> KnowledgeBundle:
        champion = request.ctx.champion
        if champion is None or champion.status != "success" or not champion.checks_passed or not champion.metrics:
            return KnowledgeBundle()
        values = {"experiment_id": champion.experiment_id, "protocol_id": champion.protocol_id,
                  "code_version": champion.code_version, "metrics": champion.metrics}
        raw = json.dumps(values, sort_keys=True, allow_nan=False)
        source = f"experiment:{champion.experiment_id}:validation"
        bundle = KnowledgeBundle(
            sources=[KnowledgeSource(
                source=source, sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(), excerpt=raw,
                conditions=f"Measured on {champion.protocol_id}; compare only with the same protocol and data.",
            )],
            diagnostics=[ResearchFeedback(
                kind="measured_champion_metrics", summary="Measured validation metrics of the current Champion.",
                evidence=[source], values=values,
            )],
        )
        if callable(getattr(self.adapter, "knowledge", None)):
            facts = self.adapter.knowledge(request.ctx.scenario, champion)
            excerpt = json.dumps(facts, ensure_ascii=False, sort_keys=True)
            bundle.sources.append(KnowledgeSource(source=f"task:{request.ctx.scenario.task_id}:source-facts",
                sha256=hashlib.sha256(excerpt.encode()).hexdigest(), excerpt=excerpt,
                conditions="Actual parent-candidate source and fixed protocol; measurements are observations, not causal proof."))
        if request.ctx.scenario.source_mode == "source":
            import ast
            from openrse.execution.methods.segments import parent_segment_evidence
            from openrse.runtime.research_context import parent_execution_facts
            from openrse.runtime.workspace import EXCLUDED_DIRECTORIES

            parent_facts = parent_execution_facts(request.ctx)
            facts_id = f"experiment:{champion.experiment_id}:execution"
            facts_json = json.dumps(parent_facts, ensure_ascii=False, sort_keys=True)
            bundle.sources.append(KnowledgeSource(source=facts_id,
                sha256=hashlib.sha256(facts_json.encode()).hexdigest(), excerpt=facts_json,
                conditions="Recorded parent execution facts; missing fields remain unknown. "
                    "Configuration snapshots and parser defaults do not override measured optimizer or model values."))
            segments = parent_segment_evidence(champion, request.ctx.scenario.protocol_id, request.ctx.scenario.metric)
            if segments is not None:
                segment_id = f"experiment:{champion.experiment_id}:segments"
                bundle.sources.append(KnowledgeSource(source=segment_id, sha256=segments["receipt_sha256"],
                    excerpt=json.dumps(segments, sort_keys=True, allow_nan=False),
                    conditions="Fixed evaluator scores for measured groups; descriptive, not a causal comparison."))
                bundle.diagnostics.append(ResearchFeedback(kind="measured_parent_segments",
                    summary="Verified group scores from the current parent's fixed evaluation.",
                    evidence=[segment_id], values=segments))

            root = champion.artifacts.workspace
            # This is source evidence, not a task-specific choice of research action.
            paths = [path for path in sorted(root.rglob("*.py"))
                     if not path.is_symlink() and not any(part in EXCLUDED_DIRECTORIES
                         for part in path.relative_to(root).parts)]
            context = self.adapter.agent_context(request.ctx.scenario) if hasattr(self.adapter, "agent_context") else {}
            entries = [context.get(key) for key in ("prediction_entry", "inference_entry", "training_entry")]
            entries = [entry for entry in entries if isinstance(entry, str)]
            entry_files = {entry.split(":", 1)[0] for entry in entries}
            paths.sort(key=lambda path: (path.relative_to(root).as_posix() not in entry_files, path.as_posix()))
            entry_bodies = {}
            for path in paths[:8]:
                raw = path.read_bytes()
                source_id = f"source:{champion.code_version}:{path.relative_to(root).as_posix()}"
                bundle.sources.append(KnowledgeSource(
                    source=source_id,
                    sha256=hashlib.sha256(raw).hexdigest(), excerpt=raw.decode("utf-8", errors="replace")[:4000],
                    conditions="Bounded excerpt of the actual parent source; inspect omitted code before assuming behavior."))
                for entry in entries:
                    file, _, function = entry.partition(":")
                    if path.relative_to(root).as_posix() != file:
                        continue
                    body = raw.decode("utf-8", errors="replace")
                    if function:
                        try:
                            node = next(n for n in ast.walk(ast.parse(body))
                                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function)
                            body = "\n".join(body.splitlines()[node.lineno - 1:node.end_lineno])
                        except (SyntaxError, StopIteration):
                            continue
                    entry_bodies[entry] = {"source": source_id, "body": body[:8000], "truncated": len(body) > 8000}
            if entry_bodies:
                bundle.diagnostics.append(ResearchFeedback(kind="parent_entrypoint_source",
                    summary="Current parent execution entrypoints, retained for baseline behavior comparison.",
                    evidence=[entry["source"] for entry in entry_bodies.values()], values=entry_bodies))
            diagnosis = complete(self.reasoner, "task_diagnostics", {
                "goal": request.ctx.scenario.goal, "scope": request.scope.model_dump(mode="json"),
                "protocol": request.ctx.scenario.protocol_id,
                "measured_parent": parent_facts,
                "observed": bundle.model_dump(mode="json"),
                "_handoff": diagnosis_handoff({
                    "goal": request.ctx.scenario.goal, "protocol": request.ctx.scenario.protocol_id,
                    "scope": request.scope.model_dump(mode="json"),
                    "observations": [item.model_dump(mode="json") for item in bundle.diagnostics],
                    "sources": [{**item.model_dump(mode="json"), "excerpt": item.excerpt[:640]}
                                for item in bundle.sources],
                }).model_dump(mode="json"),
                "observation_schema": {"measured_champion_metrics": "Program-collected fixed-protocol measurements",
                    "sources": "Supplied source IDs, hashes, excerpts and applicability conditions",
                    "diagnosis": "Agent interpretation; hypotheses and missing evidence are not new measurements"},
                "instructions": "Diagnose concrete bottlenecks relevant to the research goal using the measured parent "
                    "and actual source. Reuse measured parent segment scores when supplied; do not recompute them. "
                    "Inspect only facts needed to choose a testable next direction. Cite supplied source IDs. "
                    "Read supplied parent_entrypoint_source bodies before claiming filtering, mapping or other behavior is missing. "
                    "Separate already implemented invariants from the proposed change; inspect called helpers when necessary. "
                    "Separate interpretation, testable hypotheses and missing evidence. "
                    "Check missing_evidence against measured_parent first: its experiment, protocol, metrics, "
                    "observed_model_settings and actual execution receipts are already available, not unmeasured trials. "
                    "Distinguish an observed score from an unresolved causal mechanism or missing replication. "
                    "configuration_hints/configuration_examples (legacy source names allowed_settings/"
                    "configuration_alternatives with preset_role=optional_hints_not_source_research_limits) "
                    "are examples, not the allowed research space. Only task constraints and execution_capabilities "
                    "define hard limits. A metric ratio alone does not establish which loss mechanism dominates. "
                    "Do not replace metrics or claim a test was run without its evidence. With tools, inspect omitted code and "
                    "run only bounded diagnostics; without tools, use the provided excerpts and report unresolved facts as missing. "
                    "Do not invent performance measurements or infer causality from a single score.",
            }, diagnosis_response(bundle.sources), TaskDiagnosis)
            bundle.diagnostics.append(ResearchFeedback(kind="agent_task_diagnosis", summary=diagnosis.interpretation,
                evidence=diagnosis.evidence, values={"hypotheses": diagnosis.hypotheses,
                    "missing_evidence": diagnosis.missing_evidence, "evidence_level": "agent_interpretation"}))
        return bundle

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        return self.retrieve(request)


class HistoricalExperience:
    """Retrieve applicable, non-retracted memory without adding other sources."""

    def __init__(self, services: MethodServices):
        pass

    def retrieve(self, request: KnowledgeInput) -> KnowledgeBundle:
        memories = [memory for memory in request.ctx.memories
                    if memory.task_id == request.ctx.scenario.task_id and memory.status != "retracted"]
        sources = []
        for memory in memories:
            raw = memory.model_dump_json().encode("utf-8")
            sources.append(KnowledgeSource(
                source=f"memory:{memory.memory_id}", sha256=hashlib.sha256(raw).hexdigest(),
                excerpt="\n".join((memory.fact, memory.interpretation, memory.recommendation)),
                conditions=memory.conditions,
            ))
        return KnowledgeBundle(sources=sources, memories=memories)

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        return self.retrieve(request)


def combine_knowledge(request: KnowledgeInput, outputs: Sequence[KnowledgeBundle]) -> KnowledgeBundle:
    """Merge explicitly selected providers, retaining provenance and rejecting conflicts."""
    sources = {}
    memories = {}
    diagnostics = {}
    for bundle in outputs:
        for source in bundle.sources:
            if source.source in sources and sources[source.source] != source:
                raise ValueError(f"Conflicting knowledge source: {source.source}")
            sources[source.source] = source
        for memory in bundle.memories:
            if memory.memory_id in memories and memories[memory.memory_id] != memory:
                raise ValueError(f"Conflicting historical memory: {memory.memory_id}")
            memories[memory.memory_id] = memory
        for diagnostic in bundle.diagnostics:
            key = json.dumps(diagnostic.model_dump(mode="json"), sort_keys=True, allow_nan=False)
            diagnostics[key] = diagnostic
    return KnowledgeBundle(sources=list(sources.values()), memories=list(memories.values()),
                           diagnostics=list(diagnostics.values()))


def diagnosis_handoff(evidence):
    """The diagnosis instance owns the exploration policy; every harness sees the same facts."""
    return ReasoningHandoff(
        name="diagnosis", evidence=evidence, exploration_calls=6, submission_calls=2, phase_seconds=360,
        tool_name="submit_diagnosis", summary_field="interpretation",
        instructions="Exploration ended. Use submit_diagnosis exactly once. Cite supplied evidence IDs. "
            "Separate measured observations from interpretation and testable hypotheses. Report unresolved facts in "
            "missing_evidence. Do not claim checks or scores that were not observed.",
        inspection="Start with the supplied observations. Inspect only the smallest missing source fact "
            "needed for a testable hypothesis. Reuse measured group scores. Use input.json "
            "selectively for additional evidence and report unresolved facts in missing_evidence. ",
    )
