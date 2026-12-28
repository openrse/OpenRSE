"""Train WuKong and export public validation predictions in its task environment."""

import json
import os
import shutil
from pathlib import Path
import sys


if __package__:
    from ..autorse import worker as runtime
    from . import spec
else:
    # Task interpreters run this file directly without installing the harness.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autorse import worker as runtime

    sys.path.pop(0)
    spec = runtime.load_task_spec(__file__)


def train(base, data, out, cfg, kind):
    ck = out / "checkpoint.pt"
    work = base.parent
    script = base / "train.py"
    if not runtime.from_source():
        runtime.replace_exact(
            script,
            'dataset_dir = DATASETS_ROOT / dataset / "input"',
            f"dataset_dir = Path({str(data)!r})",
        )
        # Export validation predictions while the fitted processor and best model are still loaded.
        runtime.replace_exact(
            script,
            "scores = model.predict(test_gen)",
            "np_scores = model.predict(valid_gen)\n"
            "    import numpy as np\n"
            f"    np.save({str(work / 'scores.npy')!r}, np_scores)\n"
            "    scores = model.predict(test_gen)",
        )
        if kind == "probe":
            runtime.replace_exact(
                script,
                "model.fit(train_gen, validation_data=valid_gen, epochs=args.epochs)",
                "from itertools import islice\n"
                "    class ShortTrain:\n"
                "        def __len__(self): return min(4, len(train_gen))\n"
                "        def __iter__(self): return islice(iter(train_gen), len(self))\n"
                "    model.fit(ShortTrain(), validation_data=valid_gen, epochs=1)",
            )
        runtime.replace_exact(
            script,
            "training_seconds = time.perf_counter() - start",
            f"Path({str(work / 'steps')!r}).write_text(str(model._total_steps))\n"
            "    training_seconds = time.perf_counter() - start",
        )
    # FuxiCTR can delete or reuse this scratch tree. This trial owns its copy.
    env = os.environ.copy()
    env.pop("WUKONG_SCRATCH", None)
    env.pop("WUKONG_REUSE_SCRATCH", None)
    runtime.program(
        script,
        [
            "--dataset",
            spec.DATASET,
            "--run-name",
            "openrse",
            "--seed",
            2024,
            "--embedding-dim",
            128,
            "--num-layers",
            4,
            "--compressed-features",
            16,
            "--rank-k",
            24,
            "--learning-rate",
            cfg["learning_rate"],
        ],
        work,
        env=env,
    )
    result = work / "datasets" / spec.DATASET / "experiments/openrse"
    shutil.copy2(result / "checkpoint.pt", ck)
    shutil.copytree(result / "preprocessing", out / "preprocessing")
    if runtime.from_source():
        for name in ("inference_features.json", "inference_model.json"):
            shutil.copy2(result / name, out / "preprocessing" / name)
    steps = int(((result if runtime.from_source() else work) / "steps").read_text())
    if not steps or (kind == "probe" and not os.environ.get("OPENRSE_EXECUTION") and steps > 4):
        raise ValueError("WuKong training step budget mismatch")
    return {"steps": steps}


def evaluate(base, data, out, cfg):
    import numpy as np
    import pandas as pd

    work = base.parent
    key = json.loads((data / "metadata.json").read_text())["label_column"]
    labels = pd.read_csv(data / "validation_data.csv", usecols=[key])[key].to_numpy()
    if runtime.from_source():
        import pickle
        import train as upstream
        from fuxictr.preprocess import transform

        preprocessing = out / "preprocessing"
        with (preprocessing / "feature_processor.pkl").open("rb") as stream:
            processor = pickle.load(stream)
        processor.data_dir = str(work)
        order_column = "__openrse_row_id"
        frame = processor.read_data(str(data / "validation_data.csv"), data_format="csv")
        frame = frame.with_row_index(order_column)
        # Keep the injected row identity out of the fitted feature map so the
        # model loader ignores it; it only records the input row order.
        processor.feature_cols.append(
            {"name": order_column, "dtype": "int", "type": "numeric", "active": True}
        )
        try:
            transform(processor, processor.preprocess(frame), "reloaded-valid")
        finally:
            processor.feature_cols.pop()
        encoded = work / "reloaded-valid.parquet"
        order = pd.read_parquet(encoded, columns=[order_column])[order_column].to_numpy()
        if not np.array_equal(order, np.arange(len(labels))):
            raise ValueError("WuKong validation preprocessing changed sample order")
        params = json.loads((preprocessing / "inference_model.json").read_text())
        params["model_root"] = str(work / "reload")
        features = upstream.FeatureMap(spec.DATASET, str(preprocessing))
        features.load(str(preprocessing / "inference_features.json"), params)
        model = upstream.WuKong(features, **params)
        model.load_weights(str(out / "checkpoint.pt"))
        loader = upstream.RankDataLoader(features, stage="test", test_data=str(encoded),
                                         batch_size=1024, data_format="parquet", num_workers=0)
        scores = np.asarray(model.predict(loader.make_iterator())).reshape(-1)
    else:
        scores = np.load(work / "scores.npy").reshape(-1)
    return runtime.binary_predictions(labels, scores)


if __name__ == "__main__":
    runtime.run(spec, train, evaluate)
