"""Training-only short-probe evaluation. Formal scores always use the stock scorer."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import numpy as np
from pydantic import Field

from openrse.contracts import ResearchFeedback, ResultAnalysis
from openrse.execution.interfaces import AnalysisInput, EvaluationInput
from openrse.execution.methods.analysis import EffectAnalysisMethod, HypothesisAnalysisMethod
from openrse.execution.methods.evaluation import FixedProtocolEvaluationMethod
from openrse.execution.methods.sequence_checkpoint import CheckpointOptions, run_observer
from openrse.methods import MethodServices
from openrse.runtime.workspace import file_digest, source_digest
from openrse.tasks.autorse.provenance import input_fingerprint
from openrse.tasks.autorse.views import build_view
from openrse.workflow import write_json


class ScreenOptions(CheckpointOptions):
    evaluation_users: int = Field(default=256, ge=1, le=1024)


def validate_screen(config, leaves):
    if config.scenario.executor != "local" or config.scenario.source_mode != "source":
        raise ValueError("The sequence screen requires local source execution")


@contextmanager
def training_view(services, scenario):
    """Use the same held-out events as the framework's training projection."""
    manifest = services.adapter.manifest
    data = Path(manifest["input"])
    if input_fingerprint(data) != manifest["data_sha256"]:
        raise ValueError("Task inputs differ from the prepared manifest")
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp) / "input"
        build_view(scenario.adapter, data, view, training=True)
        if not (view / "train_sequences").is_dir():
            raise ValueError("Screening requires projected sequence histories")
        yield view


def scores(logits, labels, histories):
    """NLL before seen-item masking, ranking afterwards. IDs are one-based."""
    if (logits.ndim != 2 or len(labels) != len(logits) or len(histories) != len(labels)
            or not len(labels) or not np.isfinite(logits).all()
            or (labels < 1).any() or (labels > logits.shape[1]).any()):
        raise ValueError("Invalid inner-holdout logits or labels")
    values = logits.astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    nll = np.log(np.exp(values).sum(axis=1)) - values[np.arange(len(labels)), labels - 1]
    for row, seen in zip(values, histories):
        if (seen < 1).any() or (seen > len(row)).any():
            raise ValueError("Invalid item ID")
        row[seen - 1] = -np.inf
        if np.isfinite(row).sum() < 10:
            raise ValueError("Too few unseen items")
    top = np.argsort(-values, axis=1, kind="stable")[:, :10] + 1
    return top, float(nll.mean())


class InnerScreen(FixedProtocolEvaluationMethod):
    probe_evaluation_view = "training_inner_holdout"

    def __call__(self, request: EvaluationInput) -> dict[str, float]:
        if request.plan.kind != "probe":
            return super().__call__(request)
        s, scenario, dest = self.services, request.ctx.scenario, request.artifacts
        settings = s.method_config("evaluate.sers_inner_screen" if
            "evaluate.sers_inner_screen" in s.config.method_configs else "sers_inner_screen", ScreenOptions)
        training = json.loads((dest / "training.json").read_text())
        checkpoint = dest / "checkpoint.pt"
        version = source_digest(request.workspace)
        if (training["kind"] != "probe" or training["executor"] != "local"
                or training["local_runtime"]["python"] != scenario.python
                or training["checkpoint"] != file_digest(checkpoint)
                or training["trained_source_sha256"] != version):
            raise ValueError("Probe source, runtime or checkpoint changed")
        with training_view(s, scenario) as view:
            val = view / "validation"
            ids = np.load(val / "user_ids.npy")[:settings.evaluation_users].copy()
            labels = np.load(val / "target_items.npy")[:len(ids)].astype(np.int64)
            size = json.loads((view / "metadata.json").read_text())["items"]
            for name in ("target_items", "target_timestamps"):
                np.save(val / (name + ".npy"), np.zeros_like(ids))
            np.save(val / "user_ids.npy", ids)
            fingerprint = input_fingerprint(view)
            history = view / "train_sequences"
            path = view.parent / "logits.npz"
            payload = dict(workspace=str(request.workspace), checkpoint=str(checkpoint),
                           seed=scenario.seed, train=str(history), ids=ids.tolist())
            run_observer(s, request, payload, settings, path, "screen")
            if input_fingerprint(view) != fingerprint or source_digest(request.workspace) != version:
                raise ValueError("Probe changed its inputs")
            users, offsets, items = [np.load(history / (k + ".npy"))
                                     for k in ("user_ids", "offsets", "items")]
            index = {u: i for i, u in enumerate(users)}
            histories = [items[offsets[index[u]]:offsets[index[u]+1]] for u in ids]
            with np.load(path) as pred:
                logits = pred["logits"]
                if not np.array_equal(pred["ids"], ids) or logits.shape != (len(ids), size):
                    raise ValueError("Incomplete probe predictions")
                top, nll = scores(logits, labels, histories)
        np.savez(dest / "validation.npz", ids=ids, top=top, logits=logits)
        np.savez(dest / "truth.npz", ids=ids, labels=labels, items=size)
        receipt = {k: training[k] for k in ("source_protocol", "local_runtime", "executor",
                                              "supplementary_hashes")}
        receipt.update(protocol=request.plan.protocol_id, kind="probe",
                       evaluator="sers_inner_screen_cpu", evaluation_view=self.probe_evaluation_view,
                       view_sha256=fingerprint, inference_source_sha256=version,
                       checkpoint=file_digest(checkpoint),
                       predictions=file_digest(dest / "validation.npz"),
                       truth=file_digest(dest / "truth.npz"))
        write_json(dest / "protocol.json", receipt)
        metrics = s.adapter.read_evaluation(dest)
        return {**metrics, "inner_validation_nll": nll}


class ScreenAnalysis:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        if request.plan.kind == "probe":
            return ResultAnalysis(summary="Training-only screening result.", feedback=[
                ResearchFeedback(kind="proxy", summary="No comparison to formal validation.",
                                 evidence=[f"experiment:{request.plan.experiment_id}"],
                                 values={"metrics": request.metrics, "population": "training_inner_holdout"})])
        effect = EffectAnalysisMethod(self.services)(request)
        interpretation = HypothesisAnalysisMethod(self.services)(request)
        return interpretation.model_copy(update={"feedback": effect.feedback + interpretation.feedback})
