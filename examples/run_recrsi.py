"""Run recrsi on HSTU / Beauty using OpenRSE. Adapted from PR #4."""
from __future__ import annotations

"""Source-derived MechSpace for RecRSI."""

import ast
from collections import Counter
from itertools import combinations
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
        description="Finite allowed values for each parameter; all listed values must be implementable with exactly the same source anchors. Use an empty object for a parameterless primitive.",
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


class UnsupportedSetting(Contract):
    primitive_id: Identifier
    parameter: Identifier
    value: Scalar
    reason: Text


class CatalogReview(Contract):
    unsupported_settings: list[UnsupportedSetting] = Field(default_factory=list, description=
        "List parameter values requiring additional or different source targets. Reject the entire primitive if feasibility depends on a combination of values.")
    required_edits: dict[Identifier, list[SourceAnchor]] = Field(description=
        "For each accepted primitive, independently list existing functions or methods whose bodies must change to implement all requirements.")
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
        elif set(keys) != {anchor.key for anchor in review.required_edits.get(primitive_id, [])}:
            rejected[primitive_id] = "Declared mutation targets differ from the independent implementation review."
        if primitive_id in rejected:
            continue
        parameters = {name: list(values) for name, values in primitive.parameters.items()}
        for setting in review.unsupported_settings:
            if setting.primitive_id != primitive_id:
                continue
            values = parameters.get(setting.parameter, [])
            kept = [v for v in values if not (type(v) is type(setting.value) and v == setting.value)]
            if not kept or len(kept) == len(values):
                rejected[primitive_id] = f"Invalid or exhausted parameter domain: {setting.parameter}."
                break
            parameters[setting.parameter] = kept
        if primitive_id not in rejected:
            primitives[primitive_id] = primitive.model_copy(update={"parameters": parameters})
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


def feasible_groups(space, ids):
    """Enumerate legal sets of primitives using the same validator as selection."""
    groups = []
    for size in (1, 2, 3):
        for group in combinations(ids, size):
            interventions = [Intervention(primitive_id=key, parameters={
                name: values[0] for name, values in space.primitives[key].parameters.items()
            }) for key in group]
            try:
                resolve_program(space, MechanismProgram(
                    mode="SELECT" if size == 1 else "COMPOSE", interventions=interventions))
            except ValueError:
                continue
            groups.append(list(group))
    return groups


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
                        "Split variants into separate primitives if different choices require different code locations, e.g. creating stored state versus reusing it. "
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
                    "required_edits follow from its operation and each implementation requirement. Derive these from the source, "
                    "For every parameter value, trace construction and initialization, runtime consumption, and persistence if needed. "
                    "For a setting that requires another symbol (e.g. registering trainable state before optimizer creation), "
                    "return it in unsupported_settings with the supporting reason. required_edits refers to the surviving settings. "
                    "Reject the primitive entirely when it cannot be safely narrowed per value. Do not copy the draft anchor list. "
                    "Reject missing or unnecessary mutation targets, inert or protocol-changing "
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


"""Generate, select and bind RecRSI Research Line hypotheses."""

import hashlib
import json
from collections import Counter
from typing import Literal

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from openrse.contracts import AppConfig, Contract, ExecutionSpec, ExperimentPlan, PlanDetails, ProposalBatch, ProposalSpec, Selection
from openrse.methods import MethodServices
from openrse.proposal.interfaces import GenerateInput, PlanInput, SelectInput, complete
from openrse.proposal.methods.planning import (
    finish_plan, observation_requirements, planning_execution_context, requested_plan,
)
from openrse.tasks.base import InvalidProposalAction
from openrse.workflow import write_json


Role = Literal["mechanism_composer", "lineage_refiner", "falsification_designer", "frontier_architect"]
ROLE_INSTRUCTIONS: dict[Role, str] = {
    "mechanism_composer": "Prefer a compatible cross-axis COMPOSE. Explain how the mechanisms interact.",
    "lineage_refiner": "Use the most relevant measured lineage or mechanism feedback to refine the reference. "
                       "With no prior trial, propose a local refinement of the baseline.",
    "falsification_designer": "Prefer an isolated test whose observable result can distinguish a mechanism claim "
                              "from an alternative explanation, including a result that would refute the claim.",
    "frontier_architect": "Use the eligible peer proposals to identify an unexplored mechanism or composition. "
                          "Propose a coherent design distinct from the existing peer programs.",
}


class Hypothesis(Contract):
    program: MechanismProgram
    hypothesis: Text
    rationale: Text
    observable_prediction: Text
    verification: Text


class RoleResponse(Contract):
    hypothesis: Hypothesis | None
    abstention_reason: Text | None = None


class ResearchCandidate(Contract):
    proposal_id: str
    role: Role
    reference_experiment_id: str
    reference_code_version: str
    catalog_source_sha256: str
    hypothesis: Hypothesis
    primitives: list[Primitive]


class ResearchPool(Contract):
    candidates: list[ResearchCandidate]
    rejected: dict[Role, str] = Field(default_factory=dict)


def _pool_key(round_id):
    return f"recrsi:pool:{round_id}"


def _candidate(store, round_id, proposal_id):
    raw = store.get(_pool_key(round_id))
    if raw is not None:
        pool = ResearchPool.model_validate(raw)
        return next((item for item in pool.candidates if item.proposal_id == proposal_id), None)
    return None


def selected_mechanism(store, plan):
    if plan.kind != "formal":
        return None
    candidate = _candidate(store, plan.round_id, plan.proposal.proposal_id)
    if candidate and candidate.reference_experiment_id != plan.parent_id:
        raise ValueError("Research Line's construction reference differs from the experiment parent.")
    return candidate


def recorded_role(store, round_id):
    activated = store.get(f"round:{round_id}:active_plan")
    raw = store.get(f"execution_plan:{activated}") if activated else None
    if raw is None:
        return None
    candidate = selected_mechanism(store, ExperimentPlan.model_validate(raw))
    return candidate.role if candidate else None


def _program_key(program):
    interventions = sorted(program.interventions, key=lambda item: item.primitive_id)
    return json.dumps([item.model_dump(mode="json") for item in interventions], sort_keys=True)


def _proposal(candidate):
    hypothesis = candidate.hypothesis
    description = "; ".join(
        f"{primitive.axis} {primitive.primitive_id} at "
        + ", ".join(anchor.key for anchor in primitive.anchors)
        for primitive in candidate.primitives
    )
    return ProposalSpec(
        proposal_id=candidate.proposal_id,
        hypothesis=hypothesis.hypothesis,
        change_object=description,
        evidence=[f"reference:{candidate.reference_experiment_id}", f"mech_space:{candidate.catalog_source_sha256}",
                  hypothesis.rationale],
        expected_impact=hypothesis.observable_prediction,
        verification=hypothesis.verification,
    )


class ResearchLineGenerator:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        store, ctx = self.services.store, request.ctx
        key = _pool_key(ctx.round_id)
        raw = store.get(key)
        if raw is None:
            pool = self._generate(request)
            store.put_once(key, pool.model_dump(mode="json"))
            raw = store.get(key)
        pool = ResearchPool.model_validate(raw)
        write_json(ctx.run_dir / "rounds" / ctx.round_id / "research_line.json", pool)
        if not pool.candidates:
            raise InvalidProposalAction("Research Line produced no feasible hypothesis; see research_line.json.")
        proposals = [_proposal(candidate) for candidate in pool.candidates]
        # The framework expects one slot per role. Ineligible slots remain visible
        # in the receipt, and role_coverage can select only a recorded feasible candidate.
        for role, reason in pool.rejected.items():
            proposals.append(ProposalSpec(
                proposal_id=f"recrsi-abstain-{role}", hypothesis=f"{role} has no eligible hypothesis: {reason}",
                change_object="Ineligible role slot", expected_impact="None measured",
                verification="See the recorded rejection in research_line.json.",
            ))
        return ProposalBatch(proposals=proposals)

    def _generate(self, request):
        ctx, reference = request.ctx, request.ctx.champion
        if reference is None:
            raise InvalidProposalAction("Research Line requires a measured construction reference.")
        catalogs = [item.values for item in request.knowledge.diagnostics if item.kind == "recrsi_mechanism_space"]
        if len(catalogs) != 1:
            raise ValueError("Research Line requires one MechSpace catalog in retrieved knowledge.")
        space = MechanismSpace.model_validate(catalogs[0])
        workspace = reference.artifacts.workspace
        editable_files = self.services.adapter.editable_files(ctx.scenario, workspace, suffixes={".py"})
        symbols = {}
        for path in {anchor.path for primitive in space.primitives.values() for anchor in primitive.anchors}:
            if path in editable_files:
                symbols[path] = source_symbols(editable_files[path])
        feasible_ids = [primitive.primitive_id for primitive in space.primitives.values()
                        if all(anchor.symbol in symbols.get(anchor.path, {}) for anchor in primitive.anchors)]
        payload = {
            "goal": ctx.scenario.goal, "constraints": request.scope.constraints,
            "reference": {"experiment_id": reference.experiment_id, "code_version": reference.code_version,
                          "metrics": reference.metrics},
            "catalog": {**space.model_dump(mode="json", exclude={"primitives", "rejected"}),
                        "primitives": [space.primitives[key].model_dump(mode="json") for key in feasible_ids]},
            "historical_feedback": [entry.model_dump(mode="json") for entry in request.knowledge.memories[-6:]],
            "diagnostics": [item.model_dump(mode="json") for item in request.knowledge.diagnostics
                            if item.kind != "recrsi_mechanism_space"],
            "previous_trial": ctx.previous_trial.model_dump(mode="json") if ctx.previous_trial else None,
            "allowed_primitive_groups": feasible_groups(space, feasible_ids),
            "max_targets": space.max_targets,
            "grammar": "Choose exactly one listed allowed_primitive_groups entry. If every entry is a singleton, use SELECT. "
                       "SELECT one primitive or COMPOSE two or three distinct axes, with no incompatible pair "
                       "and no more distinct source targets than max_targets. Count the union of all listed path:symbol anchors, "
                       "including both anchors of a two-target primitive. Copy the exact IDs and choose one allowed value "
                       "for each declared parameter. Reuse the reference's training and scoring protocol. "
                       "Use the actual construction reference above as the control. Reject a proposed parameter setting already active "
                       "on this parent unless the declared intervention changes its behavior. Do not assume a fresh baseline parent. "
                       "A prediction must be observable, with an executable check independent of formal scores. "
                       "If you cannot propose a feasible design, return a null hypothesis and explain why.",
        }
        pool = ResearchPool(candidates=[])
        seen = set()
        for role, instruction in ROLE_INSTRUCTIONS.items():
            if not feasible_ids:
                pool.rejected[role] = "The reference has no remaining catalog anchors."
                continue
            role_key = f"{_pool_key(ctx.round_id)}:{role}"
            raw = self.services.store.get(role_key)
            if raw is None:
                role_input = {
                    **payload, "role": role, "role_instruction": instruction,
                    "peers": [entry.model_dump(mode="json") for entry in pool.candidates]
                    if role == "frontier_architect" else [],
                }
                response = complete(self.services.reasoner, "research_line", role_input, RoleResponse, RoleResponse)
                if response.hypothesis:
                    try:
                        resolve_program(space, response.hypothesis.program)
                    except ValueError as exc:
                        repair = dict(role_input, rejected_program=response.hypothesis.program.model_dump(),
                                      correction=str(exc))
                        response = complete(self.services.reasoner, "research_line", repair, RoleResponse, RoleResponse)
                self.services.store.put_once(role_key, response.model_dump(mode="json"))
                raw = self.services.store.get(role_key)
            response = RoleResponse.model_validate(raw)
            hypothesis = response.hypothesis
            if hypothesis is None:
                pool.rejected[role] = response.abstention_reason or "Role did not propose a hypothesis."
                continue
            try:
                primitives = resolve_program(space, hypothesis.program)
                if any(primitive.primitive_id not in feasible_ids for primitive in primitives):
                    raise ValueError("A selected mutation target is absent from the reference.")
                signature = _program_key(hypothesis.program)
                if signature in seen:
                    raise ValueError("Duplicate program and parameter settings in the current pool.")
            except ValueError as exc:
                pool.rejected[role] = str(exc)
                continue
            seen.add(signature)
            identity = [reference.experiment_id, reference.code_version, space.source_sha256, signature]
            proposal_id = "recrsi-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
            pool.candidates.append(ResearchCandidate(
                proposal_id=proposal_id, role=role, reference_experiment_id=reference.experiment_id,
                reference_code_version=reference.code_version, catalog_source_sha256=space.source_sha256,
                hypothesis=hypothesis, primitives=primitives,
            ))
        return pool


class RoleCoverageSelector:
    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: SelectInput) -> Selection:
        ctx = request.ctx
        pool = ResearchPool.model_validate(self.store.get(_pool_key(ctx.round_id)))
        ids = {item.proposal_id for item in request.proposals.proposals}
        candidates = [item for item in pool.candidates if item.proposal_id in ids]
        known_slots = {item.proposal_id for item in pool.candidates}
        known_slots.update(f"recrsi-abstain-{role}" for role in pool.rejected)
        if ids != known_slots or not candidates:
            raise ValueError("Role coverage selection requires the recorded Research Line pool.")
        previous = [recorded_role(self.store, f"{n:03d}") for n in range(1, int(ctx.round_id))]
        window_size = len(ROLE_INSTRUCTIONS)
        window_start = len(previous) // window_size * window_size
        window = Counter(previous[window_start:])
        total = Counter(previous)
        priority = {role: index for index, role in enumerate(ROLE_INSTRUCTIONS)}
        winner = min(candidates, key=lambda item: (window[item.role], total[item.role], priority[item.role]))
        return Selection(proposal_id=winner.proposal_id, rationale=(
            f"Selected {winner.role} on {winner.reference_experiment_id}; "
            f"{window[winner.role]} earlier slots in this {window_size}-round block, "
            f"{total[winner.role]} earlier slots overall. {winner.hypothesis.rationale}"
        ))


class MechanismPlanBuilder:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: PlanInput) -> PlanDetails:
        candidate = _candidate(self.services.store, request.ctx.round_id, request.proposal.proposal_id)
        reference = request.ctx.champion
        if candidate is None or reference is None or (
            candidate.reference_experiment_id, candidate.reference_code_version
        ) != (reference.experiment_id, reference.code_version):
            raise InvalidProposalAction("The selected program is missing or its construction reference has changed.")
        contract = candidate.model_dump(mode="json")
        response = requested_plan(self.services, request)

        class FrozenMechanismPlan(response):
            @model_validator(mode="after")
            def frozen_inputs(self):
                errors = []
                if self.changes:
                    errors.append("Return changes={}; source edits belong in implementation_task.")
                if self.execution.model_dump() != ExecutionSpec().model_dump():
                    errors.append("Leave changes and execution overrides empty. Return execution={} to inherit the frozen execution settings.")
                required = {(obs.kind, obs.comparison) for obs in self.observations if obs.required}
                for kind, comparison in (("intent", "invariance"), ("mechanism", "change")):
                    if (kind, comparison) not in required:
                        errors.append(f"Include a required {kind} observation with comparison={comparison}.")
                if errors:
                    raise PydanticCustomError("observation_contract", " ".join(errors))
                return self

        details = finish_plan(self.services, request, complete(
            self.services.reasoner, "build_plan", {
                "goal": request.ctx.scenario.goal,
                "proposal": request.proposal.model_dump(mode="json"),
                "constraints": request.scope.constraints,
                "frozen_mechanism": contract,
                **planning_execution_context(self.services, request),
                "observation_requirements": observation_requirements(self.services),
                "instructions": (
                    "Implement exactly the frozen program. Leave changes and execution overrides empty. "
                    "Return one required CPU intent observation with comparison=invariance: check that the same "
                    "synthetic inputs execute with valid shapes and finite values in both designs. The independent "
                    "source check already enforces that every target changed. "
                    "Return one required CPU mechanism observation with comparison=change. It must be executable "
                    "from Python source and tiny CPU tensors without the task dataset. Check both the baseline and "
                    "candidate with the same criterion. For COMPOSE distinguish the contribution of each selected "
                    "primitive, using small synthetic inputs and matching weights or a neutral control when feasible. "
                    "For each contribution spell out the measurable behavior present only in the candidate. "
                    "Do not count a tensor shape or invariant baseline already satisfies as evidence of the change."
                ),
            }, FrozenMechanismPlan, PlanDetails,
        ))
        allowed_files = sorted({anchor.path for primitive in candidate.primitives for anchor in primitive.anchors})
        task = (
            "Implement the frozen RecRSI program below on this construction reference. "
            f"Edit only {', '.join(allowed_files)}. Change every listed symbol and preserve other existing symbols. "
            "Keep the declared parameter values, launcher, training budget and evaluation protocol. "
            "Use the implementation notes only where consistent with this frozen program.\n"
            + json.dumps(contract, ensure_ascii=False, sort_keys=True)
            + "\nImplementation notes:\n" + details.implementation_task
        )
        return details.model_copy(update={"implementation_task": task})



def validate_research_line(config: AppConfig, leaves: set[str]) -> None:
    if "retrieve_knowledge.mech_space" not in leaves:
        raise ValueError("Research Line needs a retrieved mechanism catalog.")
    if "select_proposal.role_coverage" not in leaves:
        raise ValueError("Research Line requires a selector that excludes ineligible role slots.")
    if config.proposal_count != len(ROLE_INSTRUCTIONS):
        raise ValueError("Research Line requires one proposal slot for each role.")


def validate_research_consumer(config: AppConfig, leaves: set[str]) -> None:
    if "generate_proposals.research_line" not in leaves:
        raise ValueError("This method requires the hypotheses recorded by Research Line.")


"""RecRSI's frozen source-program checks at the implementation boundary."""

import ast

from openrse.contracts import AppConfig, ImplementationResult
from openrse.execution.interfaces import CandidateFailure, ImplementationInput
from openrse.execution.methods.implementation import IntentVerificationMethod
from openrse.runtime.workspace import file_digest


def validate_recrsi_implementation(config: AppConfig, leaves: set[str]) -> None:
    if "build_plan.mechanism_plan" not in leaves:
        raise ValueError("RecRSI implementation checking requires a frozen mechanism plan.")


class RecrsiImplementationMethod(IntentVerificationMethod):
    def __call__(self, request: ImplementationInput) -> ImplementationResult:
        result = super().__call__(request)
        if request.plan.kind == "formal":
            services = self.services
            try:
                candidate = selected_mechanism(services.store, request.plan)
                if candidate is None:
                    raise ValueError("The formal plan is missing its frozen source program.")
                validate_mechanism_implementation(candidate, request.ctx.champion.artifacts.workspace,
                                                  request.workspace, services.adapter, request.ctx.scenario)
            except (ValueError, FileNotFoundError) as exc:
                raise CandidateFailure({"message": str(exc)}) from exc
            services.store.set(f"recrsi:source_check:{request.plan.experiment_id}", {
                "code_version": result.code_version,
                "anchors": sorted({
                    anchor.key for primitive in candidate.primitives for anchor in primitive.anchors
                }),
            })
        return result


def validate_mechanism_implementation(candidate, parent, workspace, adapter, scenario):
    anchors = {anchor.key: anchor for primitive in candidate.primitives for anchor in primitive.anchors}
    paths = {anchor.path for anchor in anchors.values()}
    parent_files = adapter.editable_files(scenario, parent)
    candidate_files = adapter.editable_files(scenario, workspace)
    changed = set(parent_files) ^ set(candidate_files)
    changed.update(path for path in parent_files.keys() & candidate_files.keys()
                   if file_digest(parent_files[path]) != file_digest(candidate_files[path]))
    violations = []
    if outside := sorted(changed - paths):
        violations.append(f"RecRSI implementation edited files outside its recorded program: {', '.join(outside)}")
    before = {path: source_symbols(parent / path) for path in paths}
    try:
        after = {path: source_symbols(workspace / path) for path in paths if (workspace / path).is_file()}
    except SyntaxError as exc:
        raise ValueError(f"RecRSI implementation is not valid Python: {exc}") from exc
    for key, anchor in sorted(anchors.items()):
        old = before[anchor.path].get(anchor.symbol)
        new = after.get(anchor.path, {}).get(anchor.symbol)
        if old is None or new is None or ast.dump(old) == ast.dump(new):
            violations.append(f"RecRSI implementation did not change the recorded source symbol {key}.")
    for path in sorted(paths):
        current = after.get(path, {})
        for symbol, old in before[path].items():
            key = f"{path}:{symbol}"
            if key in anchors:
                continue
            new = current.get(symbol)
            if new is None or ast.dump(old) != ast.dump(new):
                violations.append(f"RecRSI implementation edited a source symbol outside its program: {key}.")
    if violations:
        raise ValueError(" ".join(violations))


"""Evolution distillation method implementations."""
import json

from pydantic import Field

from openrse.contracts import (
    Contract, DistilledExperience, ExperimentPlan, ExperimentResult, MemoryDraft, ResearchInsight,
)
from openrse.evolution.interfaces import DistillInput
from openrse.methods import MethodServices
from openrse.methods import method_prompt
from openrse.evolution.methods.evidence import research_check_summary, result_reference






class MechanismFollowUp(Contract):
    interpretation: str = Field(pattern=r"\S")
    next_question: str = Field(pattern=r"\S")
    suggested_change: str = Field(pattern=r"\S")
    expected_observation: str = Field(pattern=r"\S")


class MechanismFeedbackDistiller:
    """Carry a tested mechanism and its reference design into the next round."""

    def __init__(self, services: MethodServices):
        self.store = services.store
        self.reasoner = services.reasoner

    def __call__(self, request: DistillInput) -> DistilledExperience:
        result = request.evidence.result
        ctx = request.ctx
        plan = ExperimentPlan.model_validate(self.store.get(f"execution_plan:{result.experiment_id}"))
        if (plan.experiment_id, plan.round_id, plan.protocol_id) != (
            result.experiment_id, result.round_id, result.protocol_id
        ):
            raise ValueError("Mechanism feedback requires the experiment's recorded plan.")

        reference = ctx.champion
        if reference is None or reference.experiment_id != plan.parent_id:
            raw_reference = self.store.get(f"result:{plan.parent_id}") if plan.parent_id else None
            reference = ExperimentResult.model_validate(raw_reference) if raw_reference else None

        metric = ctx.scenario.metric
        comparable_reference = (
            reference is not None and reference.status == "success" and reference.protocol_id == result.protocol_id
        )
        reference_score = reference.metrics.get(metric) if comparable_reference else None
        score = result.metrics.get(metric) if result.status == "success" else None
        metric_delta = score - reference_score if score is not None and reference_score is not None else None
        current_best = self.store.get("champion")
        next_reference = current_best["experiment_id"] if current_best else plan.parent_id
        proposal = plan.proposal
        attempt = result.attempts[-1].evidence if result.attempts else {}
        changed_files = attempt.get("source_changes")
        record = {
            "experiment_id": result.experiment_id,
            "reference_experiment_id": plan.parent_id,
            "reference_code_version": result.parent_code_version,
            "candidate_code_version": result.evaluated_code_version or result.code_version,
            "hypothesis": proposal.hypothesis,
            "change_object": proposal.change_object,
            "expected_impact": proposal.expected_impact,
            "verification": proposal.verification,
            "planned_change": plan.details.implementation_task,
            "observed_changed_files": sorted(changed_files) if changed_files is not None else None,
            "protocol_id": result.protocol_id,
            "metric": metric,
            "direction": ctx.scenario.direction,
            "reference_score": reference_score,
            "candidate_score": score,
            "metric_delta": metric_delta,
            "execution_status": result.status,
            "disposition": result.disposition,
            "stage": result.stage,
            "error": result.error,
            "analysis_summary": result.analysis.summary if result.analysis else None,
            "check_summary": research_check_summary(result),
        }
        candidate = selected_mechanism(self.store, plan)
        if candidate:
            record["research_role"] = candidate.role
            record["mechanism_program"] = candidate.hypothesis.program.model_dump(mode="json")
            record["catalog_source_sha256"] = candidate.catalog_source_sha256
        if result.status == "failed" and not result.artifacts.workspace.is_dir():
            # Qualification can end before there is candidate source for the reasoning harness.
            follow_up = MechanismFollowUp(
                interpretation="The experiment ended without a measured outcome for the hypothesis.",
                next_question="Can the planned change pass the stage that prevented evaluation?",
                suggested_change="Resolve the recorded blocker and repeat the planned change on the reference design.",
                expected_observation=proposal.verification.strip() or "The previously blocked stage completes.",
            )
        else:
            follow_up = self.reasoner.complete("distill_experience", {
                "mechanism_record": record,
                "next_reference_experiment_id": next_reference,
                "instructions": (
                    "Interpret the outcome in the context of the tested change and its reference. "
                    "Keep measured facts separate from explanations, and keep unmeasured outcomes unresolved. "
                    "Give one open question, a concrete follow-up change on the supplied next reference, "
                    "and an observable result that would discriminate explanations. "
                    "Use the tested experiment as evidence even when it underperformed. "
                    "Preserve other mechanisms of the next reference in the suggested test."
                ),
            }, MechanismFollowUp)
        recommendation = {
            "reference_experiment_id": next_reference,
            "evidence_experiment_id": result.experiment_id,
            "next_question": follow_up.next_question,
            "suggested_change": follow_up.suggested_change,
            "expected_observation": follow_up.expected_observation,
        }
        return DistilledExperience(memories=[MemoryDraft(
            fact=json.dumps(record, ensure_ascii=False, sort_keys=True),
            interpretation=follow_up.interpretation,
            recommendation=json.dumps(recommendation, ensure_ascii=False, sort_keys=True),
            conditions=f"Task {ctx.scenario.task_id}; protocol {result.protocol_id}.",
        )])




def combine_experience(request: DistillInput, outputs: list[DistilledExperience]) -> DistilledExperience:
    return DistilledExperience(
        memories=[memory for output in outputs for memory in output.memories],
        insights=[insight for output in outputs for insight in output.insights],
    )


# Execution hints are opt-in for this paper; shared framework prompts stay unchanged.
class _PaperRunner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, task):
        if task.role == "repo_analyzer":
            task = task.model_copy(update={"context": {
                **task.context,
                "implementation_phase": "Pre-implementation: inspect whether the planned change can be made. "
                    "An unchanged checkout or absent proposed behavior is expected; the next step implements it. "
                    "Report a blocker only when the plan cannot be implemented under its frozen constraints.",
            }})
        return self.delegate.run(task)


class _PaperCheckReasoner:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def complete(self, task, payload, response_type):
        if task in {"resolve_intent_check", "repair_intent_check",
                    "resolve_mechanism_check", "repair_mechanism_check"}:
            import inspect
            from openrse.execution.check_runner import execution_record
            payload = {**payload, "checker_runtime_interface": {
                "argv1": "Read packet=json.load(open(sys.argv[1])). Candidate, parent and check_helper "
                    "are top-level keys; inputs exists only in the design-time request.",
                "execution_record": "check_helper.execution_record" + str(inspect.signature(execution_record)),
                "measurement": "For subprocesses pass CompletedProcess or the caught exception to execution_record. "
                    "For in-process measurements execute the function first; only after success append "
                    "{'name': measurement_name, 'role': 'measurement', 'completed': True, 'timed_out': False, "
                    "'returncode': None, 'exception_type': None}. Record caught exceptions with execution_record. "
                    "Never pass None as a process result; check_helper has no observe_call helper.",
            }}
        return self.delegate.complete(task, payload, response_type)


def _register_execution_hints(registry):
    from dataclasses import replace
    for harness, capability in (("mini_swe", "code"), ("mini_swe", "reason"), ("direct_llm", "reason")):
        base = registry.harnesses.factories[harness, capability][1]
        def configured(services, request, method, base=base):
            bound = base(services, request, method)
            return replace(bound, runner=_PaperRunner(bound.runner),
                           reasoner=_PaperCheckReasoner(bound.reasoner))
        registry.harnesses.register("recrsi_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register(
        "distill_experience", "mechanism_feedback", MechanismFeedbackDistiller,
        capability="reason", budget_group="feedback",
        description="Link the tested mechanism and reference design to evidence and a follow-up question.",
    )
    registry.register(
        "implement_and_check", "recrsi_implementation", RecrsiImplementationMethod,
        capability="reason", validator=validate_recrsi_implementation,
        description="Verify executable intent and enforce the source targets declared by the frozen program.",
    )
    registry.register(
        "retrieve_knowledge", "mech_space", MechSpaceProvider,
        capability="reason", config_type=MechSpaceConfig, validator=validate_mech_space,
        description="Generate, review and assemble the initial source mechanism catalog.",
    )
    registry.register(
        "generate_proposals", "research_line", ResearchLineGenerator,
        capability="reason", validator=validate_research_line,
        description="Build a feasible pool of hypotheses from research roles.",
    )
    registry.register(
        "select_proposal", "role_coverage", RoleCoverageSelector,
        capability="program", validator=validate_research_consumer,
        description="Select a feasible hypothesis by recent and overall research role coverage.",
    )
    registry.register(
        "build_plan", "mechanism_plan", MechanismPlanBuilder,
        capability="reason", validator=validate_research_consumer,
        description="Bind a selected mechanism program to the construction reference and observations.",
    )


def paper_registry():
    from openrse.methods import build_registry
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'proposal_count': 4,
 'run_root': '../../runs',
 'scenario': {'task_id': 'hstu-recrsi',
              'adapter': 'hstu',
              'goal': 'Improve full-catalog Beauty NDCG@10 with the HSTU model under the same validation '
                      'protocol.',
              'source_mode': 'source',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'command_timeout': 43200},
 'methods': {'retrieve_knowledge': ['mech_space', 'task_diagnostics', 'historical_experience'],
             'generate_proposals': 'research_line',
             'select_proposal': 'role_coverage',
             'build_plan': 'mechanism_plan',
             'implement_and_check': 'recrsi_implementation',
             'run_training': 'mechanism_verification',
             'analyze_result': ['effect_analysis', 'hypothesis_analysis'],
             'distill_experience': 'mechanism_feedback'},
 'harnesses': {'retrieve_knowledge.task_diagnostics': 'mini_swe',
               'retrieve_knowledge.mech_space': 'direct_llm',
               'generate_proposals.research_line': 'direct_llm',
               'build_plan.mechanism_plan': 'direct_llm',
               'analyze_repository.default': 'mini_swe',
               'implement_and_check.recrsi_implementation': 'direct_llm',
               'run_training.mechanism_verification': 'direct_llm',
               'analyze_result.hypothesis_analysis': 'direct_llm',
               'distill_experience.mechanism_feedback': 'direct_llm'},
 'method_configs': {'mech_space': {'max_targets': 2}},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 8192,
           'timeout_seconds': 180},
 'budget': {'max_rounds': 4, 'observation_max_calls': 24, 'wall_time_seconds': 172800}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "recrsi_" + _harness


def main():
    """Start this paper method using its embedded TASK configuration."""
    import argparse
    import copy
    import json
    import os
    from pathlib import Path
    from uuid import uuid4
    from openrse.config import _resolve_task
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.tasks.autorse.prepare import task_interpreter

    parser = argparse.ArgumentParser(description=TASK["scenario"]["goal"])
    parser.add_argument("--check", action="store_true", help="Validate method configuration without training")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model", default=os.environ.get("OPENRSE_MODEL"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = _resolve_task(copy.deepcopy(TASK), root / "configs" / "tasks")
    config.scenario.python = task_interpreter(root, config.scenario.python)
    if args.model:
        config.model.model_name = args.model
    registry = paper_registry()
    selected = registry.selected(config)
    if args.check:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return
    run_dir = args.run_dir or config.run_root / (config.scenario.task_id + "-" + uuid4().hex[:8])
    report = ResearchOrchestrator(config, run_dir, registry=registry).run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("controller_status") == "partial":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
