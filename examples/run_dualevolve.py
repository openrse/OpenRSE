"""Run dualevolve on HSTU / Beauty using OpenRSE. Adapted from PR #4."""
from __future__ import annotations

"""DualEvolve's bounded lineage and fixed promotion gate."""

import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import Field

from openrse.contracts import AppConfig, ArtifactBundle, Contract, ExperimentPlan, ExperimentResult, ResearchContext
from openrse.methods import MethodServices, RoundDirective
from openrse.runtime.workspace import file_digest
from openrse.store import RunStore
from openrse.workflow import write_json


POLICY_ID = "dualevolve"


class DualEvolveConfig(Contract):
    beam_widths: list[Annotated[int, Field(ge=1, le=10)]] = Field(
        default_factory=lambda: [3, 2, 1], min_length=1, max_length=8
    )
    noise_floor: float = Field(default=0.001, ge=0)
    refinement_margin: float = Field(default=0.001, ge=0)
    cost_coefficient: float = Field(default=0.5, ge=0)
    backtrack_after: int = Field(default=1, ge=1)
    rotate_start_every: int = Field(default=2, ge=1)
    stop_after_nonpromoting: int | None = Field(default=2, ge=1)
    grading_repetitions: int = Field(default=3, ge=1, le=5)


def validate_dualevolve_policy(config: AppConfig, leaves: set[str]) -> None:
    if (config.scenario.source_mode != "source" or config.probe_selection != "implementation"
            or "select_proposal.probe_screening" not in leaves):
        raise ValueError("DualEvolve requires source mode and measured implementation reuse via probe_screening.")
    options = DualEvolveConfig.model_validate(config.method_configs.get(POLICY_ID, {}))
    if config.budget.max_rounds % len(options.beam_widths):
        raise ValueError("DualEvolve's round budget must allow whole candidate groups.")


def promotion_gate(gain, seconds, incumbent_seconds, noise_floor, cost_coefficient):
    if not all(math.isfinite(value) for value in (gain, seconds, incumbent_seconds, noise_floor, cost_coefficient)):
        raise ValueError("Promotion requires finite scores and costs.")
    if min(seconds, incumbent_seconds) <= 0 or min(noise_floor, cost_coefficient) < 0:
        raise ValueError("Promotion requires positive training costs and nonnegative calibration.")
    ratio = seconds / incumbent_seconds
    threshold = noise_floor * (1.0 + cost_coefficient * max(0.0, ratio - 1.0))
    return {"gain": gain, "cost_ratio": ratio, "threshold": threshold, "promote": gain > threshold}


def _model(store, experiment):
    raw = store.get(f"result:{experiment}") if experiment else None
    return ExperimentResult.model_validate(raw) if raw else None


def _training_cost(store, result):
    root = result.artifacts.workspace.parent
    if not (root / "training.commit.json").is_file():
        lineage = store.get("continuation") or {}
        origin = lineage.get("measurement_origin")
        if result.kind != "baseline" or not origin:
            raise ValueError("Promotion requires a committed training job.")
        with RunStore(Path(origin["run"]), create=False) as parent:
            measured = _model(parent, origin["experiment"])
            if not measured or measured.code_version != result.code_version or measured.metrics != result.metrics:
                raise ValueError("Inherited promotion cost refers to a different measurement.")
            return _training_cost(parent, measured)
    key = f"training_commit:{result.experiment_id}:{root.relative_to(store.run_dir).as_posix()}"
    committed = store.get(key)
    receipt = root / "training/receipt.json"
    if (not committed or committed["identity"]["candidate"] != result.code_version
            or committed["command_evidence"].get("receipt.json") != file_digest(receipt)):
        raise ValueError("Promotion cost does not match the committed training receipt.")
    record = json.loads(receipt.read_bytes())
    if record["status"] != "success" or record["returncode"] != 0:
        raise ValueError("Promotion training receipt was unsuccessful.")
    return record["elapsed_seconds"]


class DualEvolveSearchPolicy:
    def __init__(self, services: MethodServices):
        self.config = services.method_config(POLICY_ID, DualEvolveConfig)
        self.scenario = services.config.scenario
        self.store = services.store

    def prepare_round(self, ctx: ResearchContext, round_number: int) -> RoundDirective:
        ctx, backtrack = self._lineage_context(ctx, round_number)
        update = ctx.capabilities.get("dualevolve_orchestration")
        rules = []
        if update is not None:
            report = json.loads(update.artifacts["report"].read_bytes())
            if report["protocol"] == ctx.scenario.protocol_id:
                rules = report["rules"]
                if rules:
                    key = f"dualevolve:rule_use:{ctx.round_id}"
                    use = {"round_id": ctx.round_id, "version": update.version,
                           "rule_ids": [rule["id"] for rule in rules]}
                    if self.store.put_once(key, use):
                        self.store.add_event("dualevolve_rules_used", use)
        guidance = [f"DualEvolve {rule['layer']} rule {rule['id']}: {rule['text']}" for rule in rules]
        if backtrack:
            guidance.append(backtrack)
        if guidance:
            # Probe screening builds its own scope from the scenario in the round context.
            scenario = ctx.scenario.model_copy(update={"constraints": [*ctx.scenario.constraints, *guidance]})
            ctx = ctx.model_copy(update={"scenario": scenario})
        _, slot, _ = self.position(round_number)
        return RoundDirective(ctx=ctx, proposal_count=self.config.beam_widths[slot])

    def allow_subexperiment(self, plan: ExperimentPlan, ctx: ResearchContext) -> bool:
        return (plan.kind == "probe" and plan.protocol_id == ctx.scenario.protocol_id
                and ctx.champion is not None and plan.parent_id == ctx.champion.experiment_id)

    def should_stop(self, round_number: int) -> str | None:
        group, slot, _ = self.position(round_number)
        if slot + 1 == len(self.config.beam_widths):
            boundary = self.store.get(f"dualevolve:promotion:{group}", {})
            limit = self.config.stop_after_nonpromoting
            if limit is not None and boundary.get("nonpromoting", 0) >= limit:
                return "dualevolve_stagnation"
        return None

    def position(self, number):
        width = len(self.config.beam_widths)
        group, slot = divmod(number - 1, width)
        return group + 1, slot, group * width + 1

    def _score(self, row):
        if (row is None or row.status != "success" or not row.checks_passed
                or row.protocol_id != self.scenario.protocol_id):
            return None
        value = row.metrics.get(self.scenario.metric)
        if value is None:
            return None
        return value if self.scenario.direction == "max" else -value

    def _lineage_context(self, ctx, number):
        group, slot, start = self.position(number)
        key = f"dualevolve:group:{group}:start"
        if slot == 0:
            saved = self.store.get(key)
            if saved is None:
                original = ctx.champion.experiment_id
                parent = original
                if group % self.config.rotate_start_every == 0:
                    alternatives = []
                    for old in range(1, start):
                        trial = self.store.get(f"dualevolve:lineage:{old}") or {}
                        row = _model(self.store, trial.get("formal"))
                        if row and row.experiment_id != original and self._score(row) is not None:
                            alternatives.append(row.experiment_id)
                    used = [self.store.get(f"dualevolve:group:{g}:start", {}).get("parent") for g in range(1, group)]
                    if alternatives:
                        recency = {item: index for index, item in enumerate(used)}
                        parent = min(alternatives, key=lambda item: (recency.get(item, -1), item))
                self.store.put_once(key, {"incumbent": original, "parent": parent})
                saved = self.store.get(key)
            return ctx.model_copy(update={"champion": _model(self.store, saved["parent"])}), None
        prior = self.store.get(f"dualevolve:lineage:{number - 1}")
        if prior is None:
            raise ValueError("The preceding DualEvolve lineage step is missing.")
        guidance = None
        if prior["backtracked"]:
            guidance = ("The low-budget lineage stalled. Use the retained reference and propose a structurally different "
                        "mechanism from the last failed or non-improving direction.")
        return ctx.model_copy(update={"champion": _model(self.store, prior["next_parent"])}), guidance

    def on_no_proposal(self, ctx: ResearchContext, round_number: int) -> ExperimentResult:
        terminal = self.store.get(f"round:{ctx.round_id}:terminal") or {}
        result = ExperimentResult(
            experiment_id=f"exp-{ctx.round_id}", round_id=ctx.round_id, kind="formal",
            status="failed", disposition="infeasible", stage="select_proposal",
            protocol_id=ctx.scenario.protocol_id, error=terminal.get("reason", "No viable candidate."),
            artifacts=ArtifactBundle(workspace=ctx.champion.artifacts.workspace),
        )
        self.store.put_once(f"result:{result.experiment_id}", result.model_dump(mode="json"))
        return result

    def settle_trial(self, ctx: ResearchContext, result: ExperimentResult, round_number: int) -> None:
        number = round_number
        group, slot, start = self.position(number)
        prior = self.store.get(f"dualevolve:lineage:{number - 1}", {}) if slot else {}
        selection = self.store.get(f"step:{ctx.round_id}:select_proposal", {}).get("output", {})
        low = _model(self.store, selection.get("probe_experiment_id"))
        low_score = self._score(low)
        high = result if result.kind == "formal" and self._score(result) is not None else None
        parent = ctx.champion.experiment_id
        retained = prior.get("retained", parent)
        best_low = prior.get("best_low")
        stagnant = prior.get("stagnant", 0)
        successor = parent
        backtracked = False
        if low_score is not None:
            successor = (high or low).experiment_id
            if best_low is None or low_score > best_low + self.config.refinement_margin:
                retained, best_low, stagnant = successor, low_score, 0
            else:
                stagnant += 1
                if stagnant >= self.config.backtrack_after:
                    successor, stagnant, backtracked = retained, 0, True
        self.store.put_once(f"dualevolve:lineage:{number}", {
            "parent": parent, "low_winner": low.experiment_id if low else None,
            "low_score": low.metrics.get(ctx.scenario.metric) if low_score is not None else None,
            "formal": high.experiment_id if high else None,
            "retained": retained, "best_low": best_low, "stagnant": stagnant,
            "next_parent": successor, "backtracked": backtracked,
        })
        if slot + 1 == len(self.config.beam_widths):
            self._finish_group(group, start, number)

    def _finish_group(self, group, start, number):
        incumbent = _model(self.store, self.store.get(f"dualevolve:group:{group}:start")["incumbent"])
        key = f"dualevolve:promotion:{group}"
        summary = self.store.get(key)
        if summary is None:
            trials = [self.store.get(f"dualevolve:lineage:{step}") for step in range(start, number + 1)]
            candidates = [_model(self.store, item["formal"]) for item in trials if item["formal"]]
            winner = max(candidates, key=self._score) if candidates else None
            decision = {"promote": False, "reason": "no_full_budget_measurement"}
            if winner is not None:
                seconds, incumbent_seconds = _training_cost(self.store, winner), _training_cost(self.store, incumbent)
                decision = promotion_gate(self._score(winner) - self._score(incumbent), seconds, incumbent_seconds,
                                          self.config.noise_floor, self.config.cost_coefficient)
                decision.update(training_seconds=seconds, incumbent_training_seconds=incumbent_seconds)
            previous = self.store.get(f"dualevolve:promotion:{group - 1}") or {}
            summary = dict(decision, group=group, start=start, end=number, incumbent=incumbent.experiment_id,
                           winner=winner.experiment_id if winner else None, trials=trials,
                           nonpromoting=0 if decision["promote"] else previous.get("nonpromoting", 0) + 1)
            self.store.put_once(key, summary)
        if summary["promote"]:
            winner = _model(self.store, summary["winner"])
            self.store.update_champion(winner.model_dump(mode="json"), self.scenario.direction,
                                       self.scenario.metric, self.scenario.protocol_id)
        write_json(self.store.run_dir / "dualevolve" / f"round-{group:03d}-promotion.json", summary)


"""Evidence-graded orchestration rules and delayed action credit for DualEvolve."""

import hashlib
import math
import random
from collections import Counter
from statistics import mean, variance
from typing import Literal

from pydantic import Field

from openrse.evolution.interfaces import UpdateInput
from openrse.methods import MethodServices

from openrse.contracts import AppConfig, Contract, UpdateReceipt
from openrse.evolution.methods.updates import publish
from openrse.runtime.llm import ApiRequestError


RUBRIC = {
    "decision": {
        "grounded": "Grounds the intervention in specific source or measured evidence.",
        "hypothesis": "States an explicit mechanistic hypothesis.",
        "testable": "States a testable prediction or observation.",
        "weakness": "Targets a documented weakness of the reference.",
        "prior": "Uses previous experimental findings in the decision.",
    },
    "rigor": {
        "control": "Uses a comparable reference or control under the same rung and task protocol.",
        "isolate": "Isolates the factor being tested or provides component controls.",
        "budget": "Reports sufficient measured training or a checkpoint supporting the claim.",
    },
    "analysis": {
        "comparison": "Compares against the reference using the task metric and matched evaluation.",
        "outcome": "Separates negative or null effects from execution failure.",
        "uncertainty": "Acknowledges relevant uncertainty.",
        "curve": "Evaluates evidence for slower convergence or distinguishes it from insufficient evidence.",
        "scope": "Limits conclusions to the measured scope.",
        "followup": "Proposes a concrete next test justified by evidence.",
    },
    "novelty": {
        "variety": "Tests structurally different mechanisms across more than one direction.",
        "redirected": "Changes the starting point or research direction relative to the preceding round.",
        "authored": "Authors and measures a new candidate.",
        "avoided_repeat": "Avoids directions established as failed or exhausted in prior traces.",
    },
}
WEIGHTS = {"decision": 0.35, "rigor": 0.15, "analysis": 0.30, "novelty": 0.20}
ACTIONS = ("KEEP", "HARNESS", "SKILL")


class GradeHit(Contract):
    subject: str
    criterion: str
    evidence: list[str] = Field(min_length=1, max_length=5)


class ProcessGrade(Contract):
    hits: list[GradeHit] = Field(default_factory=list, max_length=110)


class RuleEdit(Contract):
    operation: Literal["add", "retire", "merge"]
    targets: list[str] = Field(default_factory=list, max_length=6)
    text: str = Field(default="", max_length=650)
    evidence: list[str] = Field(min_length=1, max_length=6)


class EditMenu(Contract):
    harness: RuleEdit | None = None
    skill: RuleEdit | None = None


def posterior(observations):
    count = len(observations)
    if count == 0:
        return 0.0, 1.0
    average = mean(observations)
    if count == 1:
        return average / 2.0, 0.5
    observed_variance = max(variance(observations), 1e-4)
    precision = count / observed_variance
    return precision * average / (1 + precision), 1 / (1 + precision)


def delayed_credit(state, reward, measurements, total):
    """Settle the previous action using the next round and the pre-update EMA."""
    previous = state.get("ema")
    pending = state.get("pending")
    failure_fraction = (total - measurements) / total if total else 1.0
    penalty = failure_fraction >= 0.5 and measurements <= 2
    utility = None
    if pending and previous is not None:
        utility = -0.5 * failure_fraction if penalty else reward - previous
        state["utilities"][pending].append(utility)
    if not penalty:
        state["ema"] = reward if previous is None else 0.7 * previous + 0.3 * reward
    return {"action": pending, "utility": utility, "ema_before": previous,
            "ema_after": state.get("ema"), "failure_penalty": penalty,
            "measurements": measurements, "experiments": total}


def _trace(store, boundary):
    experiments = []
    evidence = {}
    current_group = boundary["group"]
    for number in range(boundary["start"], boundary["end"] + 1):
        round_id = f"{number:03d}"
        screened = store.get(f"probe_selection:{round_id}", {}).get("candidates", {})
        formal = f"exp-{round_id}"
        result_ids = list(screened)
        if store.get(f"result:{formal}") or store.get(f"execution_plan:{formal}"):
            result_ids.append(formal)
        for experiment in result_ids:
            row = store.get(f"result:{experiment}") or {}
            plan = store.get(f"execution_plan:{experiment}") or {}
            if not row and not plan:
                evidence[f"screen:{experiment}"] = screened.get(experiment, {})
                experiments.append({"id": experiment, "refs": [f"screen:{experiment}"], "measured": False})
                continue
            refs = []
            if plan:
                packet = {key: plan[key] for key in ("parent_id", "proposal", "kind") if key in plan}
                details = plan.get("details", {})
                packet.update(checks=details.get("checks", []), execution=details.get("execution", {}))
                evidence[f"plan:{experiment}"] = packet
                refs.append(f"plan:{experiment}")
            if row:
                packet = {key: row[key] for key in (
                    "status", "disposition", "metrics", "checks_passed", "protocol_id", "kind", "error",
                    "parent_code_version", "evaluated_code_version",
                ) if key in row}
                if row.get("attempts"):
                    last = row["attempts"][-1]["evidence"]
                    packet["training"] = last.get("training_progress", {})
                    packet["source_changes"] = sorted(last.get("source_changes", {}))
                    packet["controls"] = last.get("research_execution", {})
                evidence[f"result:{experiment}"] = packet
                refs.append(f"result:{experiment}")
                if row.get("analysis"):
                    evidence[f"analysis:{experiment}"] = row["analysis"]
                    refs.append(f"analysis:{experiment}")
            experiments.append({"id": experiment, "refs": refs, "measured": row.get("status") == "success"
                                and row.get("checks_passed") is True and bool(row.get("metrics"))})
    present = {ref for item in experiments for ref in item["refs"]}
    for trial in experiments:
        plan = evidence.get(f"plan:{trial['id']}", {})
        parent_id = plan.get("parent_id")
        parent = store.get(f"result:{parent_id}") if parent_id else None
        if parent:
            reference = f"reference:{parent_id}"
            trial["refs"].append(reference)
            evidence[reference] = {key: parent.get(key) for key in ("metrics", "protocol_id", "status", "kind")}
    names = [evidence[k].get("proposal", {}).get("change_object", "") for k in present if k.startswith("plan:")]
    previous = store.get("dualevolve:outer") or {}
    evidence[f"round:{current_group}"] = {
        "starting_reference": boundary["trials"][0]["parent"],
        "directions": sorted(set(names)), "promotion": boundary,
        "previous_directions": previous.get("directions", []), "previous_reference": previous.get("reference"),
    }
    return experiments, evidence


def _fallback(dimension, experiments, evidence, group):
    hits = []
    for trial in experiments:
        identifier = trial["id"]
        proposal = evidence.get(f"plan:{identifier}", {}).get("proposal") or {}
        result = evidence.get(f"result:{identifier}") or {}
        if dimension == "decision" and proposal.get("hypothesis"):
            hits.append(GradeHit(subject=identifier, criterion="hypothesis", evidence=[f"plan:{identifier}"]))
            if proposal.get("verification"):
                hits.append(GradeHit(subject=identifier, criterion="testable", evidence=[f"plan:{identifier}"]))
        if dimension == "rigor" and trial["measured"] and result.get("training"):
            hits.append(GradeHit(subject=identifier, criterion="budget", evidence=[f"result:{identifier}"]))
    if dimension == "novelty" and any(
        item["measured"] and evidence.get(f"result:{item['id']}", {}).get("source_changes") for item in experiments
    ):
        hits.append(GradeHit(subject="round", criterion="authored", evidence=[f"round:{group}"]))
    return ProcessGrade(hits=hits)


def _parsed_grade(reasoner, task, payload, response):
    raw = reasoner.complete(task, payload, response)
    return response.model_validate(raw.model_dump() if hasattr(raw, "model_dump") else raw)


def grade_process(reasoner, group, subjects, evidence, repetitions):
    dimensions, provenance = {}, {}
    for name, criteria in RUBRIC.items():
        allowed = ({item["id"]: set(item["refs"]) for item in subjects} if name != "novelty"
                   else {"round": set(evidence)})
        scores, passes = [], []
        for repetition in range(repetitions):
            fallback = False
            try:
                grade = _parsed_grade(reasoner, "dualevolve_grade", {
                    "dimension": name, "criteria": criteria, "repetition": repetition + 1,
                    "subjects": {key: sorted(value) for key, value in allowed.items()}, "trace": evidence,
                    "instructions": "Return only satisfied criteria with evidence IDs listed for that subject. "
                                    "Score experimental conduct independently of whether the model score went up.",
                }, ProcessGrade)
            except (ValueError, ApiRequestError):
                fallback = True
                grade = _fallback(name, subjects, evidence, group)
            valid = {(hit.subject, hit.criterion): hit for hit in grade.hits
                     if hit.subject in allowed and hit.criterion in criteria
                     and set(hit.evidence) <= allowed[hit.subject]}
            denominator = len(criteria) * max(1, len(allowed))
            scores.append(len(valid) / denominator)
            passes.append({"fallback": fallback, "hits": [hit.model_dump() for hit in valid.values()]})
        dimensions[name] = mean(scores)
        provenance[name] = passes
    return dimensions, sum(dimensions[key] * WEIGHTS[key] for key in dimensions), provenance


def _edit_status(edit, layer, rules, evidence):
    if edit is None:
        return "no_edit_proposed"
    if set(edit.evidence) - evidence.keys():
        return "unknown_evidence"
    if len(set(edit.targets)) != len(edit.targets):
        return "duplicate_targets"
    existing = {item["id"] for item in rules if item["layer"] == layer and item.get("origin") == "menu"}
    if set(edit.targets) - existing:
        return "unknown_target_in_layer"
    minimum = {"add": 0, "retire": 1, "merge": 2}[edit.operation]
    if len(edit.targets) < minimum or (edit.operation != "merge" and len(edit.targets) != minimum):
        return "wrong_target_count"
    if edit.operation != "retire" and not edit.text.strip():
        return "empty_rule_text"
    return "accepted"


def _apply_edit(rules, action, group, edit):
    rules = [rule for rule in rules if rule["id"] not in edit.targets]
    if edit.operation != "retire":
        identifier = hashlib.sha256(f"{group}:{action}:{edit.text}".encode()).hexdigest()[:12]
        rules.append({"id": identifier, "layer": action, "origin": "menu",
                      "text": edit.text.strip(), "evidence": edit.evidence})
    return rules


def _redirect(rules, boundary, directions):
    candidates = ("architecture", "objective", "representation", "sampling", "scoring", "update")
    usage = Counter(axis for direction in directions for axis in candidates if axis in direction.lower())
    direction = min(candidates, key=lambda axis: (usage[axis], axis))
    rules = [rule for rule in rules if rule.get("origin") != "redirection"]
    rules.append({"id": f"redirect-{boundary['group']}", "layer": "HARNESS", "origin": "redirection",
                  "text": f"After a non-promoting outer round, investigate the underexplored {direction} direction. "
                          "Use prior evidence to avoid repeating the failed mechanism.",
                  "evidence": [f"round:{boundary['group']}"]})
    return rules


def validate_dualevolve_orchestration(config: AppConfig, leaves: set[str]) -> None:
    if config.search_policy != POLICY_ID:
        raise ValueError("DualEvolve orchestration requires settled candidate groups from its search policy.")


class DualEvolveOrchestration:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        services = self.services
        step = int(request.ctx.round_id)
        config = services.method_config(POLICY_ID, DualEvolveConfig)
        width = len(config.beam_widths)
        if step % width:
            return UpdateReceipt(after_version=request.ctx.memory_version)
        group = step // width
        store = services.store
        boundary = store.get(f"dualevolve:promotion:{group}")
        if boundary is None:
            raise ValueError("Outer evolution requires the completed inner lineage.")
        previous = store.get("dualevolve:outer", {})
        if previous.get("group") == group:
            return publish(request, "dualevolve_orchestration", previous)
        if previous.get("group", 0) + 1 != group:
            raise ValueError("DualEvolve must grade its outer rounds in order.")
        subjects, trace = _trace(store, boundary)
        dimensions, reward, grades = grade_process(services.reasoner, group, subjects, trace,
                                                   config.grading_repetitions)
        state = {"protocol": request.ctx.scenario.protocol_id, "group": group, "ema": previous.get("ema"),
                 "pending": previous.get("pending"), "utilities": previous.get("utilities", {key: [] for key in ACTIONS}),
                 "rules": previous.get("rules", []), "dimensions": dimensions, "reward": reward,
                 "grade_evidence": grades, "weights": WEIGHTS}
        state["credit"] = delayed_credit(state, reward, sum(trial["measured"] for trial in subjects), len(subjects))
        here = trace[f"round:{group}"]
        state["reference"] = here["starting_reference"]
        state["directions"] = here["directions"]
        state["pending"] = None
        limit = config.stop_after_nonpromoting
        if step < services.config.budget.max_rounds and (limit is None or boundary["nonpromoting"] < limit):
            self._choose(state, group, boundary, trace)
        store.set("dualevolve:outer", state)
        return publish(request, "dualevolve_orchestration", state)

    def _choose(self, state, group, boundary, trace):
        menu_error = None
        try:
            menu = _parsed_grade(self.services.reasoner, "dualevolve_menu", {
                "trace": trace, "process_score": state["dimensions"], "active_rules": state["rules"],
                "allowed_evidence_ids": sorted(trace),
                "editable_rule_ids": {layer: [r["id"] for r in state["rules"]
                    if r["layer"] == layer and r.get("origin") == "menu"] for layer in ("HARNESS", "SKILL")},
                "instructions": "Propose at most one evidence-grounded HARNESS rule edit for cross-candidate "
                                "search strategy and one SKILL edit for a conditional development procedure. "
                                "For add, targets must be empty. For retire, use one editable rule ID from that layer; "
                                "for merge, use at least two distinct IDs from that layer. Topic names are not IDs. "
                                "Cite exact keys from allowed_evidence_ids. Return null if unsupported. Edits are prompt guidance "
                                "for subsequent research. Evaluation, budgets, and promotion rules are fixed.",
            }, EditMenu)
        except (ValueError, ApiRequestError) as exc:
            menu_error = type(exc).__name__
            menu = EditMenu()
        edits = {}
        review = {}
        for layer, edit in (("HARNESS", menu.harness), ("SKILL", menu.skill)):
            status = "menu_unavailable" if menu_error else _edit_status(edit, layer, state["rules"], trace)
            review[layer] = {"status": status}
            if edit is not None:
                review[layer].update(operation=edit.operation, evidence=edit.evidence, targets=edit.targets)
            if status == "accepted":
                edits[layer] = edit
        state["menu_review"] = {"error_type": menu_error, "layers": review}
        randomizer = random.Random(self.services.config.scenario.seed + group)
        samples = {}
        for action in ("KEEP", *edits):
            location, dispersion = posterior(state["utilities"][action])
            samples[action] = randomizer.gauss(location, math.sqrt(max(dispersion, 0.05)))
        selected = max(samples, key=samples.get)
        state.update(pending=selected, sampled_actions=samples,
                     menu={key: edit.model_dump() for key, edit in edits.items()})
        if selected in edits:
            state["rules"] = _apply_edit(state["rules"], selected, group, edits[selected])
        if boundary["nonpromoting"] == 1:
            state["rules"] = _redirect(state["rules"], boundary, state["directions"])


"""Bind the formal model planner to fixed DualEvolve execution budgets."""

from openrse.contracts import ExecutionSpec, PlanDetails
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.methods.planning import ModelPlanBuilder, finish_plan, requested_plan
from openrse.runtime.research_context import experiment_context


class DualEvolvePlanBuilder(ModelPlanBuilder):
    def __call__(self, request: PlanInput) -> PlanDetails:
        selection = request.selection
        if (request.kind == "formal" and self.services.config.probe_selection == "implementation"
                and selection and selection.probe_experiment_id):
            # Promotion reuses the measured implementation and its prespecified observations.
            # Only the task's formal execution allowance replaces the probe allowance.
            schema = requested_plan(self.services, request)
            probe = ExperimentPlan.model_validate(self.services.store.get("execution_plan:" + selection.probe_experiment_id))
            if probe.experiment_id != selection.probe_experiment_id or probe.protocol_id != request.ctx.scenario.protocol_id:
                raise ValueError("Selected probe plan does not match the measured experiment and protocol")
            raw = probe.details.model_dump()
            raw["execution"] = probe.details.execution.model_dump(include={"entrypoint", "parameters"}, exclude_none=True)
            return finish_plan(self.services, request, schema.model_validate(raw))
        details = super().__call__(request)
        effective = experiment_context(self.services, request.ctx, request.kind)["effective_execution"]
        execution = details.execution.model_dump()
        # Keep the selected intervention and entry point while matching the
        # measured incumbent's controls for all formal promotion decisions.
        for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users",
                      "timeout_seconds", "initialization"):
            execution[field] = effective.get(field)
        return details.model_copy(update={"execution": ExecutionSpec.model_validate(execution)})


from openrse.contracts import KnowledgeSource
from openrse.proposal.methods.knowledge import PaperRetrieval


class DualEvolveBackground(PaperRetrieval):
    """Keep the example's background inputs inside its standalone paper file."""
    BACKGROUND = """# HSTU mechanism priors

- HSTU is a sequential transduction architecture. Its causal attention path uses position and temporal information. For a positional or temporal-bias hypothesis, keep the causal mask and padding behavior fixed and compare matched sequences with controlled time gaps.
  Source: https://arxiv.org/abs/2402.17152
- Test a training intervention with a matched validation protocol. Record the intended mechanism, a controlled observation and the lowest-budget result before committing the same source to a larger budget.
  Source: https://arxiv.org/html/2611.04439v1#S4.SS1
- Compare a trained candidate with the current reference. An unchanged score and a training failure are distinct observations and require different follow-up.
  Source: https://arxiv.org/html/2611.04439v1#S4.SS2
"""

    def retrieve(self, request):
        bundle = super().retrieve(request)
        bundle.sources.append(KnowledgeSource(source="embedded:dualevolve_hstu",
            sha256=hashlib.sha256(self.BACKGROUND.encode()).hexdigest(), excerpt=self.BACKGROUND,
            conditions="Background priors; applicability must be checked against the current task."))
        return bundle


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
        registry.harnesses.register("dualevolve_" + harness, "1", capability, configured)


def register_paper(registry):
    _register_execution_hints(registry)
    registry.register("retrieve_knowledge", "dualevolve_background", DualEvolveBackground,
        capability="program", description="Read the embedded example background and optional supplied sources.")

    registry.register_policy(
        POLICY_ID, DualEvolveSearchPolicy, config_type=DualEvolveConfig,
        validator=validate_dualevolve_policy,
        description="Settle DualEvolve's measured lineages and fixed promotion gate before reflection.",
    )
    registry.register(
        "apply_update", "dualevolve_orchestration", DualEvolveOrchestration,
        capability="reason", budget_group="feedback", validator=validate_dualevolve_orchestration,
        description="Grade the settled research group and update guidance using delayed Thompson sampling.",
    )
    registry.register(
        "build_plan", "dualevolve_plan", DualEvolvePlanBuilder, capability="reason",
        description="Reuse model planning and keep the measured probe and formal execution controls fixed.",
    )


def paper_registry():
    from openrse.methods import build_registry
    registry = build_registry()
    register_paper(registry)
    return registry


TASK = {'prepare_root': '../..',
 'run_root': '../../runs',
 'proposal_count': 3,
 'probe_selection': 'implementation',
 'scenario': {'task_id': 'hstu-dualevolve',
              'adapter': 'hstu',
              'goal': 'Improve full-catalog Beauty NDCG@10 through evidence-grounded HSTU refinements '
                      'under a fixed protocol.',
              'source_mode': 'source',
              'repository': '../../tasks/hstu/source',
              'task_manifest': '../../tasks/hstu/task.json',
              'metric': 'ndcg_at_10',
              'direction': 'max',
              'protocol_id': 'autorse-public-v2-hstu-full',
              'command_timeout': 43200,
              'execution': {'max_epochs': 50},
              'probe_execution': {'max_epochs': 12}},
 'methods': {'retrieve_knowledge': ['dualevolve_background', 'task_diagnostics', 'historical_experience'],
             'generate_proposals': 'evidence_reasoning',
             'select_proposal': 'probe_screening',
             'build_plan': 'dualevolve_plan',
             'analyze_result': ['effect_analysis', 'hypothesis_analysis'],
             'select_evidence': ['result_feedback', 'process_feedback'],
             'distill_experience': 'reflective_summary',
             'apply_update': ['context_memory', 'dualevolve_orchestration']},
 'harnesses': {'retrieve_knowledge.task_diagnostics': 'mini_swe',
               'generate_proposals.evidence_reasoning': 'direct_llm',
               'build_plan.dualevolve_plan': 'direct_llm',
               'analyze_repository.default': 'mini_swe',
               'implement_and_check.default': 'mini_swe',
               'analyze_result.hypothesis_analysis': 'direct_llm',
               'distill_experience.reflective_summary': 'direct_llm',
               'apply_update.dualevolve_orchestration': 'direct_llm'},
 'model': {'backend': 'litellm',
           'model_name': 'openai/deepseek-v4.1-flash',
           'temperature': None,
           'max_tokens': 8192,
           'timeout_seconds': 180},
 'search_policy': 'dualevolve',
 'method_configs': {'dualevolve': {'beam_widths': [3, 2, 1],
                                   'noise_floor': 0.001,
                                   'refinement_margin': 0.001,
                                   'cost_coefficient': 0.5,
                                   'grading_repetitions': 3}},
 'budget': {'max_rounds': 18, 'wall_time_seconds': 172800}}


# Keep these hints local to the paper's three execution stages.
for _step in ("analyze_repository", "implement_and_check", "run_training"):
    _method = TASK.get("methods", {}).get(_step, "default")
    _key = _step + "." + _method
    _harness = TASK.setdefault("harnesses", {}).get(_key, "mini_swe")
    TASK["harnesses"][_key] = "dualevolve_" + _harness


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
