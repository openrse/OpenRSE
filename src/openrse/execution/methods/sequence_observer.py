"""CPU checkpoint observations on visible training histories only. Run in the task interpreter."""
import hashlib
import importlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_profiles(path, fingerprint, events, size):
    """Optional JSON: training_sha256, items by one-based ID, ratings in items.npy order."""
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    if data["training_sha256"] != fingerprint:
        raise ValueError("Item metadata is bound to another sequence order")
    ratings = np.asarray(data["ratings"], dtype=float)
    if ratings.shape != events.shape or not np.all((ratings >= 1) & (ratings <= 5)):
        raise ValueError("Provide one 1–5 rating per visible training event")
    catalog = data["items"]
    for i in range(1, size + 1):
        item = catalog[str(i)]
        if not isinstance(item["title"], str) or not item["title"].strip():
            raise ValueError("Missing aligned title")
        if not isinstance(item["categories"], list) or not item["categories"] or not all(
            isinstance(x, str) and x.strip() for x in item["categories"]
        ):
            raise ValueError("Missing aligned categories")
    counts = np.bincount(events, minlength=size + 1)
    means = np.bincount(events, weights=ratings, minlength=size + 1) / counts.clip(1)
    return catalog, ratings, means


def cosine(a, b):
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0


def pair_similarity(audience, ids):
    return float(np.mean([cosine(audience[i], audience[j]) for i, j in itertools.combinations(ids, 2)]))


def user_view(items, top, audience, profiles, start):
    recent = items[-12:]
    history_sets = [audience[i] for i in recent]
    similarities = [[cosine(audience[j], audience[i]) for i in items] for j in top]
    history_pop = float(np.mean([math.log1p(len(audience[i])) for i in items]))
    list_pop = float(np.mean([math.log1p(len(audience[i])) for i in top]))
    within = pair_similarity(audience, top)
    diagnostics = dict(history_similarity=float(np.mean([max(s) for s in similarities])),
                       list_similarity=within, popularity_gap=list_pop - history_pop)
    traits = {"activity_train_events": len(items)}
    if profiles:
        catalog, ratings, means = profiles
        traits["rating_deviation_mse_lower_is_more_conforming"] = float(
            np.mean((ratings[start:start + len(items)] - means[items]) ** 2))
        traits["distinct_history_categories"] = len({c for i in items for c in catalog[str(i)]["categories"]})
    else:
        traits["mean_log_popularity_proxy"] = history_pop
        traits["recent_cooccurrence_diversity_proxy"] = 1 - pair_similarity(audience, recent)

    def describe(item):
        row = {"training_users": len(audience[item])}
        if profiles:
            info = catalog[str(item)]
            row.update(title=info["title"][:150], categories=info["categories"][:4])
        return row

    history = []
    for j, item in enumerate(recent):
        row = describe(item)
        if profiles:
            row["rating"] = float(ratings[start + len(items) - len(recent) + j])
        history.append(row)
    ranked = []
    for j, item in enumerate(top):
        row = describe(item)
        row.update(rank=j + 1, best_history_match=max(similarities[j]),
                   last_item_match=cosine(audience[item], history_sets[-1]))
        ranked.append(row)
    # No user IDs, timestamps, ratings outside train, or hidden next items in the LLM packet.
    return diagnostics, {"traits": traits, "recent_history_oldest_first": history,
                         "top10": ranked, "mean_top10_cooccurrence_similarity": within}


def top10(scores, seen):
    scores = scores.clone()
    scores[torch.as_tensor(np.unique(seen), dtype=torch.long) - 1] = -torch.inf
    return scores.topk(10).indices.numpy() + 1


def churn(left, right):
    return 1 - len(set(left) & set(right)) / len(left)


@torch.inference_mode()
def collect(request):
    torch.set_num_threads(2)
    torch.manual_seed(request["seed"])
    rng = np.random.default_rng(request["seed"])
    root = Path(request["train"])
    fingerprint = {}
    for name in ("user_ids", "items", "timestamps", "offsets"):
        with (root / (name + ".npy")).open("rb") as handle:
            h = hashlib.sha256()
            for block in iter(lambda: handle.read(1 << 20), b""):
                h.update(block)
            fingerprint[name] = h.hexdigest()
    offsets = np.load(root / "offsets.npy")
    items = np.load(root / "items.npy").astype(np.int64)
    times = np.load(root / "timestamps.npy")
    size = request["size"]
    profiles = read_profiles(request["metadata"], fingerprint, items, size)
    audience = [set() for _ in range(size + 1)]
    for idx, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        for item in items[a:b]:
            audience[item].add(idx)
    popularity = np.array([len(x) for x in audience])
    median_pop = np.median(popularity[1:])
    lengths = np.diff(offsets)
    eligible = np.flatnonzero(lengths >= 3)
    sample = rng.choice(eligible, request["diagnostic_users"], replace=False)
    # Uniform sample and negatives are independent of the model; the same rows recur each round.
    model, padded_batch = load_model(request)
    weights = F.normalize(model.item_embedding.weight.detach().float(), dim=-1)
    if weights.shape[0] != size + 1:
        raise ValueError("Item embedding must retain the one-based catalog and padding row")
    comparisons = rng.choice(np.arange(1, size + 1), min(129, size), replace=False)
    rows, users, negatives = [], [], []
    median_length = np.median(lengths[eligible])
    for number, idx in enumerate(sample):
        a, b = int(offsets[idx]), int(offsets[idx + 1])
        history, stamps = items[a:b], times[a:b]
        target = int(history[-1])
        prefix = history[:-1]
        swapped = prefix.copy()
        swapped[-2:] = prefix[-2:][::-1]
        streams = [history, prefix, swapped, prefix[:-1]]
        clocks = [stamps, stamps[:-1], stamps[:-1], stamps[:-2]]
        batch = padded_batch(streams, clocks, model.max_length)
        queries = model.query(*(torch.as_tensor(x) for x in batch))
        logits = model.score_hidden(queries).float()
        if logits.shape != (4, size) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite full-catalog scores")
        top = top10(logits[0], history)
        reference = top10(logits[1], prefix)
        unseen = np.ones(size, dtype=bool)
        unseen[history - 1] = False
        negative = int(rng.choice(np.flatnonzero(unseen)))
        negatives.append(negative)
        target_logits = logits[:, target - 1]
        others = comparisons[comparisons != target][:128]
        features, packet = user_view(history, top, audience, profiles, a)
        if number < request["simulator_users"]:
            users.append(packet)
        features.update(
            embedding_cosine=float((weights[others] @ weights[target]).mean()),
            margin=float(target_logits[1] - logits[1, negative]),
            hard_margin=float(target_logits[1] - logits[1, unseen].max()),
            swap_churn=churn(reference, top10(logits[2], prefix)),
            swap_logit=float(abs(target_logits[2] - target_logits[1])),
            swap_query=float(1 - F.cosine_similarity(queries[1], queries[2], dim=0)),
            remove_last_churn=churn(reference, top10(logits[3], prefix)),
            remove_last_logit=float(abs(target_logits[3] - target_logits[1])),
            query_norm=float(queries[1].norm()), score_spread=float(logits[1, unseen].std()),
            history_length=len(history), length_band="short" if len(history) <= median_length else "long",
            popularity_band="tail" if popularity[target] <= median_pop else "head",
        )
        if profiles:
            features["target_category"] = profiles[0][str(target)]["categories"][-1]
        rows.append(features)
    sample_hash = hashlib.sha256(sample.astype("<i8").tobytes() + np.array(negatives, dtype="<i8").tobytes()
                                 + comparisons.astype("<i8").tobytes()).hexdigest()
    return dict(training_sha256=fingerprint, sample_sha256=sample_hash, rows=rows, users=users,
                profile="aligned_metadata" if profiles else "training_only_proxies")


def load_model(request):
    root = Path(request["workspace"]).resolve()
    sys.path.insert(0, str(root))

    def resolve(symbol):
        module, name = symbol.split(":")
        target = (root / (module + ".py")).resolve()
        if target.parent != root or not target.is_file():
            raise ValueError("Missing workspace checkpoint interface: " + module)
        obj = importlib.import_module(module)
        if Path(obj.__file__).resolve() != target:
            raise ValueError("Checkpoint interface imported from outside the workspace")
        return getattr(obj, name)

    state = torch.load(request["checkpoint"], map_location="cpu", weights_only=True)
    model = resolve(request["model_factory"])(**state["model_config"])
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval(), resolve(request["pad_batch"])


@torch.no_grad()
def predict(request, dest):
    """Worker sees projected histories and user IDs, never the scoring labels."""
    torch.set_num_threads(2)
    torch.manual_seed(request["seed"])
    root = Path(request["train"])
    ids = np.asarray(request["ids"])
    users, offsets, items, times = [np.load(root / (name + ".npy"))
                                   for name in ("user_ids", "offsets", "items", "timestamps")]
    index = {int(uid): pos for pos, uid in enumerate(users)}
    model, pad = load_model(request)
    output = []
    for start in range(0, len(ids), 64):
        batch = [index[int(uid)] for uid in ids[start:start + 64]]
        slices = [slice(offsets[i], offsets[i + 1]) for i in batch]
        arrays = pad([items[s] for s in slices], [times[s] for s in slices], model.max_length)
        scores = model.score_hidden(model.query(*(torch.as_tensor(x) for x in arrays)))
        output.append(scores.float().cpu().numpy())
    np.savez(dest, ids=ids, logits=np.concatenate(output))


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    if payload["mode"] == "screen":
        predict(payload, sys.argv[1])
    elif payload["mode"] == "diagnosis":
        observations = collect(payload)
        Path(sys.argv[1]).write_text(json.dumps(observations, allow_nan=False), encoding="utf-8")
    else:
        raise ValueError("Unknown observer mode")
