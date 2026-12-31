"""Evolution updates method implementations."""
import json
from openrse.workflow import write_json
from openrse.contracts import CapabilityUpdate, MemoryDraft, MemoryRecord, UpdateReceipt
from openrse.evolution.interfaces import UpdateInput
from openrse.methods import MethodServices
from openrse.evolution.methods.evidence import result_reference


class ContextMemoryUpdater:
    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        reusable = [i for i in request.experience.insights if i.kind == "reusable_method"]
        if any(i.kind not in {"reusable_method","experiment_facts"} for i in request.experience.insights):
            raise NotImplementedError(
                "The default context-memory updater does not support insights; "
                "select an apply_update method that handles their kinds."
            )
        drafts = list(request.experience.memories)
        for insight in request.experience.insights:
            if insight.kind == "experiment_facts":
                drafts.append(MemoryDraft(fact=json.dumps(insight.content, sort_keys=True),
                    interpretation="Observed under the recorded protocol", conditions=insight.conditions,
                    recommendation="Use only for comparisons under the same protocol."))
        for insight in reusable:
            drafts.append(MemoryDraft(fact=f"Recorded method in {request.result.experiment_id}",
                interpretation="Tentative procedure from observed experiment",
                conditions=insight.conditions, recommendation=json.dumps(insight.content, ensure_ascii=False)))
        if not drafts:
            raise ValueError("The default context-memory updater requires at least one memory.")
        records = []
        for index, draft in enumerate(drafts):
            suffix = "" if index == 0 else f"-{index + 1}"
            records.append(MemoryRecord(
                **draft.model_dump(),
                memory_id=f"memory-{request.result.experiment_id}{suffix}",
                source_experiment=request.result.experiment_id,
                task_id=request.ctx.scenario.task_id,
                evidence=list(dict.fromkeys([result_reference(request.result), *[
                    ref for row in [*request.evidence.result_feedback, *request.evidence.process]
                    for ref in row.evidence]])),
            ))
        self.store.apply_memory(
            f"evolve-{request.result.experiment_id}",
            [record.model_dump(mode="json") for record in records],
        )
        version = self.store.get("memory_version", 0)
        return UpdateReceipt(
            after_version=version,
            memory_ids=[record.memory_id for record in records],
            updates=[CapabilityUpdate(target="context_memory", version=str(version))],
        )


class SelectionStatisticsUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        from dataclasses import replace
        from openrse.contracts import ExperimentResult
        terminal = self.services.store.get(f"round:{request.ctx.round_id}:terminal", {})
        results = [request.result]
        if terminal.get("state") == "no_viable_proposal":
            results = [ExperimentResult.model_validate(raw) for ref in terminal.get("evidence", [])
                       if ref.startswith("result:") and (raw := self.services.store.get(ref))
                       and raw.get("kind") == "probe" and raw.get("round_id") == request.ctx.round_id]
        rows = self.services.store.get("selection_statistics", {})
        for result in results:
            rows[result.experiment_id] = observation(self.services.store, replace(request, result=result))
        self.services.store.set("selection_statistics", rows)
        groups = {}
        for item in rows.values():
            key = json.dumps([item["protocol"],item["parent"],item["action"]],sort_keys=True)
            group = groups.setdefault(key, {"measured":0,"failed":0,"total_gain":0.0})
            if item["gain"] is None:
                group["failed"] += 1
            else:
                group["measured"] += 1
                group["total_gain"] += item["gain"]
        self.services.store.set("action_statistics",groups)
        return publish(request, "selection_statistics", {"observations":rows,"groups":groups}, store=self.services.store)


class ResearchToolsUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        row = observation(self.services.store, request)
        rule = {"protocol":row["protocol"], "parent":row["parent"],
                "deprioritize":[row["action"]] if row["action"] and row["gain"] is not None
                                and row["gain"] <= 0 else []}
        if request.ctx.scenario.source_mode == "source":
            from openrse.evolution.policy import active_rules
            rules = {entry["id"]: entry for entry in active_rules(self.services, request.ctx)}
            proposal = row["proposal"]
            condition = {"change_object": proposal["change_object"]}
            evidence = [result_reference(request.result)]
            if row["gain"] is not None and row["gain"] <= 0:
                identifier = request.result.experiment_id + "-deprioritize"
                rules[identifier] = {"id": identifier, "kind": "deprioritize", "condition": condition,
                    "evidence": evidence, "reason": "Observed nonpositive gain; deprioritize this direction, do not forbid exploration."}
            if row["gain"] is None:
                identifier = request.result.experiment_id + "-check"
                rules[identifier] = {"id": identifier, "kind": "require_check", "condition": condition,
                    "evidence": evidence, "check": "Before expensive execution, reproduce or rule out the failure "
                    f"recorded in {result_reference(request.result)} for this research direction. "
                    "Record the check and observed result; do not weaken the original hypothesis criterion."}
            rule.update(format_version=2, rules=list(rules.values()),
                        changed=any(key.startswith(request.result.experiment_id + "-") for key in rules),
                        scope="Versioned research rules; no arbitrary tool or harness code generation")
        return publish(request, "research_tools", rule, store=self.services.store)


class ResearchModelUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        from openrse.evolution.policy import fit, predict
        row = observation(self.services.store, request)
        records = self.services.store.get("research_observations", {})
        records[request.result.experiment_id] = row
        self.services.store.set("research_observations", records)
        history = self.services.config.policy_observations
        from openrse.evolution.policy import read_observations, read_checkpoint
        previous = read_observations(history, row["protocol"]) if history else []
        # Imported observations and resumed local rows must not double count one experiment.
        unique = {}
        for item in [*previous, *records.values()]:
            identity = (item["run"], item.get("experiment") or json.dumps(item, sort_keys=True))
            if identity in unique and unique[identity] != item:
                raise ValueError("Conflicting research observations for the same experiment")
            unique[identity] = item
        valid = [r for r in unique.values() if r["protocol"] == row["protocol"]
                 and r["action"] and r["gain"] is not None]
        train = [r for r in valid if r["run"] != row["run"]]
        holdout = [r for r in valid if r["run"] == row["run"]]
        old = request.ctx.capabilities.get("research_model")
        files = dict(old.artifacts) if old else {}
        report = {"train":len(train), "held_out":len(holdout), "promoted":False,
                  "reason": "Independent training observations and current-run holdout are required"}
        observation_path = request.ctx.run_dir / "policies" / request.result.experiment_id / "observations.json"
        self.services.store.stage_artifact(observation_path, list(unique.values()))
        files["observations"] = observation_path
        # Stable handoff path; versioned capability artifacts above remain immutable.
        handoff_path = request.ctx.run_dir / "policies" / "observations.json"
        self.services.store.stage_artifact(handoff_path, list(unique.values()))
        if not previous and valid:
            bootstrap_path = request.ctx.run_dir / "policies" / request.result.experiment_id / "bootstrap.json"
            self.services.store.stage_artifact(bootstrap_path, fit(valid, row["protocol"]))
            bootstrap = read_checkpoint(self.services.store.resolve_artifact_path(bootstrap_path), row["protocol"])
            files["bootstrap_checkpoint"] = bootstrap_path
            report.update(bootstrap_available=True, bootstrap_training_count=bootstrap["training_count"],
                          bootstrap_activated=True, mode="online_exploration",
                          reason="Current-run observations train an exploratory policy for the next round; independent quality validation is unavailable")
        if train and holdout:
            candidate = fit(train, row["protocol"])
            path = files.get("checkpoint") or self.services.config.research_checkpoint
            incumbent = read_checkpoint(path, row["protocol"]) if path else {"weights":{}}
            if row["run"] in incumbent.get("training_runs", []):
                raise ValueError("Research checkpoint training run overlaps current held-out run")
            def loss(model):
                return sum((predict(model, r.get("proposal") or r["action"], r["parent_score"])-r["gain"])**2
                           for r in holdout)/len(holdout)
            report.update(candidate_loss=loss(candidate), incumbent_loss=loss(incumbent))
            if report["candidate_loss"] < report["incumbent_loss"]:
                checkpoint = request.ctx.run_dir / "policies" / request.result.experiment_id / "model.json"
                self.services.store.stage_artifact(checkpoint, candidate)
                files["checkpoint"] = checkpoint
                report["promoted"] = True
                report["reason"] = "Candidate lowered independent held-out error"
            else:
                report["reason"] = "Candidate did not lower independent held-out error"
        return publish(request, "research_model", report, files, store=self.services.store)


def observation(store, request):
    result, ctx = request.result, request.ctx
    plan = store.get(f"execution_plan:{result.experiment_id}")
    if not plan or not ctx.champion:
        raise ValueError("Policy update requires an attributed plan and parent")
    score = ctx.champion.metrics[ctx.scenario.metric]
    delta = result.metrics.get(ctx.scenario.metric)
    gain = (None if delta is None or result.status != "success" or not result.checks_passed
            else (delta-score)*(1 if ctx.scenario.direction=="max" else -1))
    action = plan["proposal"].get("action") or plan["details"]["changes"]
    if ctx.scenario.source_mode == "source" and not plan["proposal"].get("action"):
        proposal = plan["proposal"]
        action = ({"source_intervention": proposal["intervention_id"]} if proposal.get("intervention_id")
                  else {"change_object": proposal["change_object"], "hypothesis": proposal["hypothesis"]})
    record = {"run":ctx.run_dir.name,"protocol":result.protocol_id,"parent":ctx.champion.code_version,
            "parent_score":score,"action":action, "experiment":result.experiment_id,
            "source":result.code_version, "gain":gain,"status":result.status}
    if ctx.scenario.source_mode == "source":
        from openrse.evolution.policy import descriptor
        record["proposal"] = descriptor(plan["proposal"])
    return record


def publish(request, target, content, files=None, *, store=None):
    path = request.ctx.run_dir / "policies" / request.result.experiment_id / (target+".json")
    if store is not None:
        store.stage_artifact(path, content)
    else:
        write_json(path, content)
    return UpdateReceipt(after_version=request.ctx.memory_version, updates=[CapabilityUpdate(
        target=target, version=request.result.experiment_id, artifacts={**(files or {}),"report":path})])


def combine_updates(request: UpdateInput, outputs: list[UpdateReceipt]) -> UpdateReceipt:
    """Validate all staged outputs before the apply step publishes the capability versions."""
    memory_ids = [memory_id for output in outputs for memory_id in output.memory_ids]
    updates = [update for output in outputs for update in output.updates]
    if len(memory_ids) != len(set(memory_ids)):
        raise ValueError("Composed updates contain duplicate memory IDs.")
    targets = [update.target for update in updates]
    if len(targets) != len(set(targets)):
        raise ValueError("Composed updates contain duplicate capability targets.")
    if any(output.after_version < request.ctx.memory_version for output in outputs):
        raise ValueError("An update component cannot reduce the context-memory version.")
    return UpdateReceipt(
        after_version=max([request.ctx.memory_version, *(output.after_version for output in outputs)]),
        memory_ids=memory_ids,
        updates=updates,
    )
