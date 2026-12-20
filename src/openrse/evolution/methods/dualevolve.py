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
from openrse.evolution.methods.dualevolve_policy import DualEvolveConfig, POLICY_ID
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


def _valid_edit(edit, layer, rules, evidence):
    if edit is None or set(edit.evidence) - evidence.keys() or len(set(edit.targets)) != len(edit.targets):
        return False
    existing = {item["id"] for item in rules if item["layer"] == layer and item.get("origin") == "menu"}
    limits = {"add": 0, "retire": 1, "merge": 2}
    if set(edit.targets) - existing or len(edit.targets) < limits[edit.operation]:
        return False
    if edit.operation in {"add", "retire"} and len(edit.targets) != limits[edit.operation]:
        return False
    return edit.operation == "retire" or bool(edit.text.strip())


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
        try:
            menu = _parsed_grade(self.services.reasoner, "dualevolve_menu", {
                "trace": trace, "process_score": state["dimensions"], "active_rules": state["rules"],
                "instructions": "Propose at most one evidence-grounded HARNESS rule edit for cross-candidate "
                                "search strategy and one SKILL edit for a conditional development procedure. "
                                "Use add, retire, or merge. Return null if unsupported. Edits are prompt guidance "
                                "for subsequent research. Evaluation, budgets, and promotion rules are fixed.",
            }, EditMenu)
        except (ValueError, ApiRequestError):
            menu = EditMenu()
        edits = {layer: value for layer, value in (("HARNESS", menu.harness), ("SKILL", menu.skill))
                 if _valid_edit(value, layer, state["rules"], trace)}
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
