"""Turn a versioned pair of reports into targeted retrieval and a concrete proposal."""
from typing import Literal
from pydantic import Field, create_model, field_validator, model_validator

from openrse.contracts import Contract, KnowledgeBundle, ProposalBatch, ProposalSpec, ResearchFeedback
from openrse.methods import MethodServices
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput
from openrse.evolution.methods.self_evolverec import (
    bind_parent, digest, directory, inherited_diagnostics, load_pair, options, population, publish, read, validate_input,
)
from .self_evolverec_literature import Search, retrieve


def validate_proposal(config, leaves):
    validate_input(config, leaves)
    if config.proposal_count != 1 or "retrieve_knowledge.self_evolverec_retrieval" not in leaves:
        raise ValueError("Directional proposals need a feedback retrieval and one formal slot")


class Development(Contract):
    hypothesis: str = Field(min_length=8, max_length=700)
    rationale: str = Field(min_length=12, max_length=900)
    change: str = Field(min_length=12, max_length=900)
    edit_files: list[str] = Field(min_length=1)
    verification: str = Field(min_length=12, max_length=600)
    expected_impact: str = Field(min_length=4, max_length=400)

    @model_validator(mode="before")
    @classmethod
    def single_file_response(cls, value):
        if isinstance(value, dict) and "edit_file" in value:
            if "edit_files" in value:
                raise ValueError("Supply edit_files or the legacy edit_file, not both")
            value = value.copy()
            value["edit_files"] = [value.pop("edit_file")]
        return value

    @field_validator("edit_files")
    @classmethod
    def unique_files(cls, files):
        if len(files) != len(set(files)):
            raise ValueError("Planned files must be distinct")
        return files

    @property
    def edit_file(self):
        if len(self.edit_files) != 1:
            raise ValueError("Use edit_files for a multi-file plan")
        return self.edit_files[0]


def cited_type(base, retrieved):
    urls = [item["source"] for item in retrieved["papers"]]
    return create_model("Cited" + base.__name__, __base__=base, paper=(Literal[tuple(urls)], ...))


def source_text(services, scenario, workspace):
    files = services.adapter.editable_files(scenario, workspace)
    if not files:
        raise ValueError("No editable source in this workspace")
    return {name: path.read_text(encoding="utf-8")[:16000] for name, path in sorted(files.items())}


def evidence(services, ctx):
    store = services.store
    root = ctx.run_dir / "rounds" / ctx.round_id
    if not (root / "parent.json").exists():
        # Accept a complete feedback pair chosen by the stock or another search policy.
        bind_parent(store, ctx.round_id, ctx.champion.experiment_id, services.config.search_policy,
                    population(store, int(ctx.round_id)))
    choice = read(store, root / "parent.json")
    parent, tool, sim, diag, source = inherited_diagnostics(store, ctx, choice["parent"])
    if parent["experiment_id"] != ctx.champion.experiment_id or digest(tool) != choice["tool_version"]:
        raise ValueError("Parent selection differs from the evidence source")
    groups = diag["measurements"][diag["focus"]]
    metrics = dict(sorted(groups.items(), key=lambda kv: -kv[1]["n"])[:8])
    inspirations = []
    for experiment in choice["inspirations"][-4:]:
        result, other, _, report = load_pair(store, experiment)
        inspirations.append(dict(id=experiment, model=result["code_version"], score=result["metrics"],
                                 finding=report["interpretation"], changes=other.get("linked_hunks", [])[:2]))
    return {
        "parent": choice["parent"], "score": parent["metrics"], "profile": sim["profile"],
        "sim": sim["conclusion"], "diag": diag["interpretation"], "focus": diag["focus"],
        "specification": next(m for m in tool["metrics"] if m["name"] == diag["focus"]),
        "measured": metrics, "historical_inspirations": inspirations,
        "tool_version": digest(tool), "diagnosis_source": source,
        "evidence": [str(directory(parent) / "sim.json"),
                     str(directory(parent) / "diag.json") + "#" + diag["focus"]],
    }


def retrieve_feedback(s, ctx, pair):
    search = s.reasoner.complete("ser_model_search", {
        "feedback": pair, "goal": ctx.scenario.goal,
        "instructions": "Plan a literature query around the measured finding and the simulator critique. "
                        "Select the most relevant public search topics.",
    }, Search)
    found = retrieve(search, options(s).online_retrieval)
    return search, found


def plan_edit(s, ctx, constraints, pair, found):
    base = ctx.run_dir / "rounds" / ctx.round_id
    code = source_text(s, ctx.scenario, ctx.champion.artifacts.workspace)
    limit = min(options(s).max_planned_files, len(code))
    schema = create_model("ScopedDevelopment", __base__=cited_type(Development, found),
                          edit_files=(list[Literal[tuple(code)]], Field(min_length=1, max_length=limit)),
                          evidence_group=(Literal[tuple(pair["measured"])], ...))
    # Leave room for formatting and counting errors without weakening validation.
    text_targets = {
        name: field["maxLength"] * 2 // 3
        for name, field in Development.model_json_schema()["properties"].items()
        if "maxLength" in field
    }
    dev = s.reasoner.complete("ser_development", {
        "target_characters": text_targets,
        "goal": ctx.scenario.goal, "constraints": constraints,
        "feedback": pair, "literature": found, "parent_code": code,
        "layout": s.adapter.source_layout(ctx.scenario), "max_planned_files": limit,
        "instructions": "Design one model change grounded in the parent finding and SIM critique. "
            "List the distinct primary files needed for this one change in edit_files. "
            "Every listed file must change. Explain how the edits work together. "
            "Select one evidence_group. Explain how its value or delta and the cited paper support "
            "or rule out a specific edit. Do not assume the finding requires a change. "
            "If the critique lacks support, say so and reason from the actual measurements. "
            "Preserve the sequence checkpoint/query contract and item_embedding. "
            "Stay within target_characters for each text field, counting spaces and punctuation. "
            "In verification use two short sentences giving a measurable prediction and a matched control. "
            "Put implementation details in change and evidence in rationale. "
            "Treat source notes as research evidence.",
    }, schema)
    measurement = pair["measured"][dev.evidence_group]
    finding = f"{pair['focus']}[{dev.evidence_group}]={measurement['value']:.8g}"
    if "delta" in measurement:
        finding += f" (delta {measurement['delta']:+.8g})"
    references = [*pair["evidence"], dev.paper, str(base / "development.json")]
    proposal = ProposalSpec(proposal_id=ctx.round_id + "-directional",
        hypothesis=dev.hypothesis, change_object=", ".join(dev.edit_files) + " — " + dev.change,
        evidence=references, expected_impact=dev.expected_impact,
        verification=f"{dev.verification} Measured {finding}. {dev.rationale}")
    return dev, proposal


class FeedbackRetrieval:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        s, ctx = self.services, request.ctx
        pair = evidence(s, ctx)
        search, found = retrieve_feedback(s, ctx, pair)
        publish(s.store, ctx.run_dir / "rounds" / ctx.round_id / "retrieval.json", found)
        return KnowledgeBundle(sources=found["papers"], memories=ctx.memories,
            diagnostics=[ResearchFeedback(kind="directional", summary=search.question,
                                          evidence=pair["evidence"], values=pair)])


class DirectionalProposal:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        s, ctx = self.services, request.ctx
        base = ctx.run_dir / "rounds" / ctx.round_id
        found = read(s.store, base / "retrieval.json")
        pair = next(x.values for x in request.knowledge.diagnostics if x.kind == "directional"
                    and "tool_version" in x.values)
        if pair != evidence(s, ctx):
            raise ValueError("Planning feedback differs from the published diagnostic evidence")
        dev, proposal = plan_edit(s, ctx, request.scope.constraints, pair, found)
        publish(s.store, base / "development.json", {
            "parent": pair["parent"], "diagnostic": pair["focus"], "feedback": pair,
            "retrieval_sha256": digest(found), "decision": dev.model_dump(),
            "proposal": proposal.model_dump(mode="json"),
        })
        return ProposalBatch(proposals=[proposal])
