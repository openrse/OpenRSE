"""Source-derived MechSpace for RecRSI."""

import ast
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt, StrictStr

from openrse.contracts import AppConfig, Contract, KnowledgeBundle, ResearchFeedback
from openrse.methods import MethodServices
from openrse.proposal.interfaces import KnowledgeInput, complete
from openrse.runtime.workspace import source_digest
from openrse.tasks.base import InvalidProposalAction
from openrse.workflow import write_json


Axis = Literal["representation", "scoring", "objective", "update", "architecture", "sampling"]
Text = Annotated[str, Field(pattern=r"\S", max_length=1000)]
Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
Scalar = StrictBool | StrictInt | StrictFloat | StrictStr


class MechSpaceConfig(Contract):
    max_targets: int = Field(default=2, ge=1, le=12)


def validate_mech_space(config: AppConfig, leaves: set[str]) -> None:
    if config.scenario.source_mode != "source":
        raise ValueError("MechSpace requires a task supporting editable Python source.")


class SourceAnchor(Contract):
    path: str
    symbol: str

    @property
    def key(self) -> str:
        return f"{self.path}:{self.symbol}"


class Primitive(Contract):
    primitive_id: Identifier
    axis: Axis
    anchors: list[SourceAnchor] = Field(min_length=1)
    operation: Text
    implementation_requirements: list[Text] = Field(min_length=1, max_length=5)
    effect_path: Text
    parameters: dict[Identifier, Annotated[list[Scalar], Field(min_length=1, max_length=8)]] = Field(
        default_factory=dict, max_length=5,
        description="Finite allowed values for each parameter; use an empty object for a parameterless primitive.",
    )


class CatalogDraft(Contract):
    primitives: list[Primitive] = Field(min_length=1, max_length=16)


class ReviewDecision(Contract):
    primitive_id: Identifier
    reason: Text


class Incompatibility(Contract):
    left: Identifier
    right: Identifier
    reason: Text


class CatalogReview(Contract):
    accepted_ids: list[Identifier] = Field(max_length=16)
    rejected: list[ReviewDecision] = Field(default_factory=list, max_length=16)
    incompatible_pairs: list[Incompatibility] = Field(default_factory=list, max_length=120)


class MechanismSpace(Contract):
    source_sha256: str
    max_targets: int = MechSpaceConfig().max_targets
    primitives: dict[str, Primitive]
    incompatible_pairs: list[Incompatibility] = Field(default_factory=list)
    rejected: dict[str, str] = Field(default_factory=dict)


class Intervention(Contract):
    primitive_id: Identifier
    parameters: dict[Identifier, Scalar] = Field(default_factory=dict, max_length=5)


class MechanismProgram(Contract):
    mode: Literal["SELECT", "COMPOSE"]
    interventions: list[Intervention] = Field(min_length=1, max_length=3)


def source_symbols(path: Path) -> dict[str, ast.AST]:
    module = ast.parse(path.read_bytes(), filename=path.name)
    result = {}
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[f"{node.name}.{child.name}"] = child
    return result


def source_evidence(adapter, scenario):
    evidence = {}
    editable_files = adapter.editable_files(scenario, suffixes={".py"})
    for name, path in sorted(editable_files.items()):
        lines = path.read_text(encoding="utf-8").splitlines()
        for name_in_file, node in source_symbols(path).items():
            excerpt = lines[node.lineno - 1:node.end_lineno]
            if len(excerpt) > 125:
                excerpt = [*excerpt[:80], "# Middle of function omitted.", *excerpt[-44:]]
            anchor = SourceAnchor(path=name, symbol=name_in_file)
            evidence[anchor.key] = {
                **anchor.model_dump(),
                "lines": [node.lineno, node.end_lineno],
                "source": "\n".join(excerpt),
            }
    return evidence


def assemble_catalog(draft, review, anchors, source_sha256, max_targets=MechSpaceConfig().max_targets):
    accepted = set(review.accepted_ids)
    rejected = {decision.primitive_id: decision.reason for decision in review.rejected}
    counts = Counter(primitive.primitive_id for primitive in draft.primitives)
    primitives = {}
    for primitive in draft.primitives:
        primitive_id = primitive.primitive_id
        keys = [anchor.key for anchor in primitive.anchors]
        if counts[primitive_id] != 1:
            rejected[primitive_id] = "Duplicate primitive ID."
        elif len(keys) != len(set(keys)) or set(keys) - anchors:
            rejected[primitive_id] = "Duplicate or unknown editable source anchor."
        elif len(keys) > max_targets:
            rejected[primitive_id] = f"Primitive exceeds the configured limit of {max_targets} source targets."
        elif primitive_id not in accepted:
            rejected.setdefault(primitive_id, "Reviewer did not accept this primitive.")
        if primitive_id not in rejected:
            primitives[primitive_id] = primitive
    pairs = {}
    for rule in review.incompatible_pairs:
        pair = tuple(sorted((rule.left, rule.right)))
        if rule.left != rule.right and set(pair) <= primitives.keys():
            pairs.setdefault(pair, Incompatibility(left=pair[0], right=pair[1], reason=rule.reason))
    if not primitives:
        raise InvalidProposalAction("MechSpace review left no valid source primitive.")
    return MechanismSpace(source_sha256=source_sha256, max_targets=max_targets, primitives=primitives,
                          incompatible_pairs=[pairs[key] for key in sorted(pairs)], rejected=rejected)


def resolve_program(space, program):
    """Resolve exact catalog operations or reject before a proposal can be selected."""
    ids = [item.primitive_id for item in program.interventions]
    count = len(ids)
    if (program.mode == "SELECT" and count != 1) or (program.mode == "COMPOSE" and count not in {2, 3}):
        raise ValueError("SELECT requires one intervention; COMPOSE requires two or three.")
    if len(set(ids)) != count or set(ids) - space.primitives.keys():
        raise ValueError("Program repeats a primitive or uses an unknown primitive.")
    primitives = [space.primitives[primitive_id] for primitive_id in ids]
    if len({primitive.axis for primitive in primitives}) != count:
        raise ValueError("A composition must use distinct intervention axes.")
    if any({rule.left, rule.right} <= set(ids) for rule in space.incompatible_pairs):
        raise ValueError("Program combines incompatible primitives.")
    target_keys = {anchor.key for primitive in primitives for anchor in primitive.anchors}
    if len(target_keys) > space.max_targets:
        raise ValueError(f"Program exceeds the configured limit of {space.max_targets} source targets.")
    for intervention, primitive in zip(program.interventions, primitives, strict=True):
        if intervention.parameters.keys() != primitive.parameters.keys():
            raise ValueError(f"Parameter names differ from {primitive.primitive_id}'s declared contract.")
        for name, value in intervention.parameters.items():
            if not any(type(value) is type(option) and value == option for option in primitive.parameters[name]):
                raise ValueError(f"Parameter {name} is outside {primitive.primitive_id}'s allowed values.")
    return primitives


def catalog_key(task_id, source_sha256):
    return f"recrsi:space:{task_id}:{source_sha256}"


class MechSpaceProvider:
    def __init__(self, services: MethodServices):
        self.services = services
        qualified_key = "retrieve_knowledge.mech_space"
        key = qualified_key if qualified_key in services.config.method_configs else "mech_space"
        self.config = services.method_config(key, MechSpaceConfig)

    def __call__(self, request: KnowledgeInput) -> KnowledgeBundle:
        ctx = request.ctx
        scenario = ctx.scenario
        digest = source_digest(scenario.repository)
        key = catalog_key(scenario.task_id, digest)
        raw = self.services.store.get(key)
        if raw is None:
            evidence = source_evidence(self.services.adapter, scenario)
            if not evidence:
                raise InvalidProposalAction("MechSpace requires an editable Python source anchor.")
            payload = {
                "task": scenario.task_id, "goal": scenario.goal, "constraints": request.scope.constraints,
                "editable_source": list(evidence.values()), "max_mutation_targets": self.config.max_targets,
            }
            draft_key = f"{key}:draft"
            raw_draft = self.services.store.get(draft_key)
            if raw_draft is None:
                draft = complete(self.services.reasoner, "mech_space_generate", {
                    **payload,
                    "instructions": (
                        "Return 6 to 8 concise source-derived mechanism primitives as one JSON object. "
                        "Each primitive specifies exactly one axis, existing editable anchors, an implementation recipe, "
                        "a runtime effect path, and finite allowed values for tunables if needed. "
                        "Cover the six axes wherever feasible. Keep each primitive individually implementable; "
                        "allow compatible composition with other axes. Declare every existing symbol that must change. New helpers stay in declared editable files. "
                        "Use short text fields and no Markdown. Preserve causal masking, data splits, checkpoint and evaluation interfaces."
                    ),
                }, CatalogDraft, CatalogDraft)
                self.services.store.put_once(draft_key, draft.model_dump(mode="json"))
                raw_draft = self.services.store.get(draft_key)
            draft = CatalogDraft.model_validate(raw_draft)
            review = complete(self.services.reasoner, "mech_space_review", {
                **payload, "draft": draft.model_dump(mode="json"),
                "instructions": (
                    "Independently audit the catalog against source. Accept only concrete mechanisms whose "
                    "listed symbols exist and each needs an edit. Reject missing or unnecessary mutation targets, inert or protocol-changing "
                    "proposals and explain rejection. List any accepted pair with conflicting effects or semantics. "
                    "Return one JSON object. Do not add primitives, broaden scope, or change the supplied IDs."
                ),
            }, CatalogReview, CatalogReview)
            space = assemble_catalog(draft, review, set(evidence), digest, self.config.max_targets)
            self.services.store.put_once(key, space.model_dump(mode="json"))
            raw = self.services.store.get(key)
        space = MechanismSpace.model_validate(raw)
        if space.max_targets != self.config.max_targets:
            raise ValueError("The stored MechSpace belongs to a different source-target limit.")
        write_json(ctx.run_dir / "mechanism_space.json", space)
        return KnowledgeBundle(diagnostics=[ResearchFeedback(
            kind="recrsi_mechanism_space", summary=f"{len(space.primitives)} reviewed source primitives.",
            evidence=[f"initial_source:{digest}"], values=space.model_dump(mode="json"),
        )])
