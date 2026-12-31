"""Train IntSR and export public validation predictions in its task environment."""

import json
import os
import shutil
from pathlib import Path
import sys


if __package__:
    from ..autorse import worker as runtime
    from ..autorse.execution_support import _set_arg
    from . import spec
else:
    # Task interpreters run this file directly without installing the harness.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autorse import worker as runtime
    from autorse.execution_support import _set_arg

    sys.path.pop(0)
    spec = runtime.load_task_spec(__file__)


# IntSR.parse_model_args options needed to reconstruct the model and its inputs.
# Keep training controls, augmentation and protocol-owned paths out of predict.py.
_PREDICTION_PARAMETERS = {
    "intsr_dim", "qdb_layers", "max_relative_position", "relative_time_buckets",
    "absolute_time_buckets", "dsf_num_scenarios", "dsf_layers", "prediction_mode",
    "historical_query_include_item", "candidate_scorer_layers", "separate_task_embedding",
    "query_backend", "normalize_precomputed_queries",
}


def _prediction_args(args):
    request = os.environ.get("OPENRSE_EXECUTION")
    if request:
        for name, value in json.loads(request)["execution"].get("parameters", {}).items():
            key = name.removeprefix("--").replace("-", "_")
            if key in _PREDICTION_PARAMETERS:
                args = _set_arg(args, "--" + key, value)
    return args


def query_args(data, cfg):
    train = data / "train_data"
    return [
        "--query_backend",
        "precomputed_qwen",
        "--query_feature_path",
        train / "features/qwen3_0.6b_last_fp16.npz",
        "--session_pos_items_path",
        train / "vocab/src_session_pos_items.npy",
        "--query_augmentation_beta",
        "0.0",
        "--separate_task_embedding",
        "1",
        "--prediction_mode",
        "ranking_mlp",
        "--historical_query_include_item",
        "0",
        "--candidate_scorer_layers",
        "2",
        "--normalize_precomputed_queries",
        cfg["normalize_precomputed_queries"],
    ]


def intsr_gpu_arg():
    """Map inherited CUDA_VISIBLE_DEVICES for upstream IntSR entrypoints.

    Both upstream main.py and predict.py overwrite os.environ['CUDA_VISIBLE_DEVICES']
    with --gpu. Preserve unset default ('0'), forward explicit GPU IDs/UUIDs/masks,
    and map disabled masks ('', '-1') to 'cpu' rather than exposing host GPU 0.
    """
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return "0"
    visible = os.environ["CUDA_VISIBLE_DEVICES"].strip()
    if not visible or visible == "-1":
        return "cpu"
    return visible


def intsr_validation_argv(data, out, cfg):
    # The upstream parser requires both I/O arguments even when using its model
    # and public validation loader directly instead of its test submission CLI.
    return list(
        map(
            str,
            [
                "predict",
                "--gpu",
                intsr_gpu_arg(),
                "--data",
                "Amazon",
                "--train-data",
                data / "train_data",
                "--unlabeled",
                "unused",
                "--checkpoint",
                out / "checkpoint.pt",
                "--output",
                out / "validation.npz",
                "--random_seed",
                2024,
                "--num_workers",
                0,
                *query_args(data, cfg),
            ],
        )
    )


def adapt_intsr_windows(base):
    # The upstream Unix-only import supplies one optional training log field.
    runner = base / "utils/Runner.py"
    runtime.replace_exact(runner, "import resource\n", "")
    runtime.replace_exact(runner, "max_rss_bytes=%d", "max_rss_bytes=%s")
    runtime.replace_exact(
        runner,
        "resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024",
        "'unavailable'",
    )


def train(base, data, out, cfg, kind):
    ck = out / "checkpoint.pt"
    work = base.parent
    if os.name == "nt" and not runtime.from_source():
        adapt_intsr_windows(base)
    args = [
        "--model",
        "IntSR",
        "--data",
        "Amazon",
        "--data_root",
        data / "train_data",
        "--model_path",
        work / "output",
        "--log_path",
        work / "train.log",
        "--metadata_path",
        work / "metrics.json",
        "--time",
        "openrse",
        "--gpu",
        intsr_gpu_arg(),
        "--num_workers",
        0,
        "--random_seed",
        2024,
        "--epoch",
        6,
        "--batch_size",
        32,
        "--eval_batch_size",
        32,
        "--early_stop",
        0,
        *query_args(data, cfg),
    ]
    runtime.program(base / "main.py", args, base)
    shutil.copy2(work / "output/best.pt", ck)
    if (work / "output/rec_pretrain_best.pt").exists():
        shutil.copy2(work / "output/rec_pretrain_best.pt", out / "rec.pt")


def evaluate(base, data, out, cfg):
    import numpy as np

    if runtime.from_source():
        args = _prediction_args(intsr_validation_argv(data, out, cfg)[1:])
        args[args.index("--unlabeled") + 1] = str(data / "requests.pkl")
        if (out / "rec.pt").is_file():
            args.extend(["--rec-checkpoint", str(out / "rec.pt")])
        runtime.program(base / "predict.py", args, base)
        with np.load(out / "validation.npz", allow_pickle=False) as values:
            return (
                dict(
                    ids=values["sample_ids"],
                    groups=values["task_ids"],
                    candidates=values["candidate_items"],
                    scores=values["scores"],
                ),
                {},
            )
    import torch
    import predict as upstream

    ck = out / "checkpoint.pt"
    os.chdir(base)
    sys.argv = intsr_validation_argv(data, out, cfg)
    args = upstream.parser_with_model_args()
    args.device = torch.device("cuda")
    upstream.const.init_setting_Amazon(args.train_data)
    upstream.utils.setup_seed(args.random_seed)
    model = upstream.IntSR(args)
    vocab = upstream.utils.load_pickle(upstream.const.user_vocab)
    from utils.dataset import RecDataSet, SrcDataSet

    parts, candidates, groups, expected = [], [], [], []
    for index, cls in enumerate((RecDataSet, SrcDataSet)):
        rec = out / "rec.pt"
        model.load_model(str(rec if index == 0 and rec.exists() else ck))
        ds = cls(
            "val",
            vocab,
            session_items=np.load(args.session_pos_items_path, mmap_mode="r"),
        )
        frame = ds.sampler.data
        expected.append(
            np.column_stack([frame["item_id"].to_numpy(), np.stack(frame["neg_items"])])
        )
        with torch.no_grad():
            model.eval()
            for batch in upstream.make_loader(ds, args):
                candidates.append(
                    torch.cat(
                        (batch["item"].reshape(-1, 1), batch["neg_items"]), dim=1
                    ).numpy()
                )
                scores = model.predict(upstream.utils.batch_to_gpu(batch, args.device))
                parts.append(scores.cpu().numpy())
        groups.extend([index] * len(ds))
    fixed = np.concatenate(expected)
    ids = np.arange(len(fixed))
    predictions = dict(
        ids=ids,
        scores=np.concatenate(parts),
        candidates=np.concatenate(candidates),
        groups=groups,
    )
    truth = dict(ids=ids, labels=fixed[:, 0], candidates=fixed, groups=groups)
    return predictions, truth


if __name__ == "__main__":
    runtime.run(spec, train, evaluate)
