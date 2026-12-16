"""RecRSI's frozen source-program checks at the implementation boundary."""

import ast

from openrse.contracts import AppConfig, ImplementationResult
from openrse.execution.interfaces import CandidateFailure, ImplementationInput
from openrse.execution.methods.implementation import IntentVerificationMethod
from openrse.proposal.methods.mechanism_space import source_symbols
from openrse.proposal.methods.research_line import selected_mechanism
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
    if outside := sorted(changed - paths):
        raise ValueError(f"RecRSI implementation edited files outside its recorded program: {', '.join(outside)}")
    before = {path: source_symbols(parent / path) for path in paths}
    try:
        after = {path: source_symbols(workspace / path) for path in paths if (workspace / path).is_file()}
    except SyntaxError as exc:
        raise ValueError(f"RecRSI implementation is not valid Python: {exc}") from exc
    for key, anchor in sorted(anchors.items()):
        old = before[anchor.path].get(anchor.symbol)
        new = after.get(anchor.path, {}).get(anchor.symbol)
        if old is None or new is None or ast.dump(old) == ast.dump(new):
            raise ValueError(f"RecRSI implementation did not change the recorded source symbol {key}.")
    for path in sorted(paths):
        current = after.get(path, {})
        for symbol, old in before[path].items():
            key = f"{path}:{symbol}"
            if key in anchors:
                continue
            new = current.get(symbol)
            if new is None or ast.dump(old) != ast.dump(new):
                raise ValueError(f"RecRSI implementation edited a source symbol outside its program: {key}.")
