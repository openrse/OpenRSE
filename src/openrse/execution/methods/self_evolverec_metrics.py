"""Generate read-only Python metrics from bounded numerical expressions."""
import ast
import math
from statistics import mean, median, pstdev

SIGNALS = {
    "embedding_cosine": "Average cosine between the training target and 128 sampled item embeddings",
    "margin": "Observed last training item logit minus a uniform unseen negative logit",
    "hard_margin": "Observed last training item logit minus the largest unseen negative logit",
    "swap_churn": "Fraction of prefix Top-10 replaced after swapping its last two item IDs at fixed times",
    "swap_logit": "Absolute change in training-target logit after that swap",
    "swap_query": "One minus cosine similarity of the two query representations",
    "remove_last_churn": "Fraction of prefix Top-10 replaced when the last prefix event is removed",
    "remove_last_logit": "Absolute training-target logit change on removing the last prefix event",
    "query_norm": "L2 norm of the unperturbed prefix query",
    "score_spread": "Standard deviation of unseen item logits",
    "list_similarity": "Mean pairwise training co-occurrence cosine within full-history Top-10",
    "history_similarity": "Mean best training co-occurrence cosine to history for full-history Top-10",
    "popularity_gap": "Top-10 minus history mean log(1 + training user count)",
    "history_length": "Length of the visible training history",
}
REDUCERS = {"mean": mean, "median": median, "std": pstdev,
            "negative_share": lambda xs: mean(x < 0 for x in xs)}
GROUPS = ("all", "length_band", "popularity_band", "target_category")


def seed_metrics(with_categories):
    metrics = [
        dict(name="embedding_collapse", expression="embedding_cosine", reduction="mean", group="all",
             question="Do unrelated items share a common embedding direction?"),
        dict(name="target_margin", expression="margin", reduction="mean", group="length_band",
             question="How does discrimination vary with history length?"),
        dict(name="poor_margin", expression="margin", reduction="negative_share",
             group="target_category" if with_categories else "popularity_band",
             question="Where does the training target score below the sampled negative?"),
    ]
    return metrics


def expression_source(expression):
    """Only produce source for arithmetic over measured features. No raw text is executed."""
    tree = ast.parse(expression.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("Diagnostic expression is too complex")
    fields = set()

    def render(node):
        if isinstance(node, ast.Name) and node.id in SIGNALS:
            fields.add(node.id)
            return f"row[{node.id!r}]"
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 100:
            return repr(float(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{render(node.operand)})"
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            return f"({render(node.left)} {op} {render(node.right)})"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in ("abs", "min", "max", "ratio") and len(node.args) == (1 if name == "abs" else 2):
                return f"{name}({', '.join(render(arg) for arg in node.args)})"
        raise ValueError("Use known signals and +, -, *, abs, min, max or ratio")

    source = render(tree.body)
    if not fields - {"history_length"}:
        raise ValueError("A diagnostic must use a model or recommendation signal")
    return source


def program(metrics):
    """Reject duplicate computations, including simple renaming of an inherited probe."""
    formulas, names, lines = set(), set(), ["def measure(row):", "    return {"]
    for spec in metrics:
        name = spec["name"]
        if spec["group"] not in GROUPS or spec["reduction"] not in REDUCERS:
            raise ValueError("Invalid diagnostic group or reduction")
        expression = expression_source(spec["expression"])
        signature = (expression, spec["group"], spec["reduction"])
        if name in names or signature in formulas:
            raise ValueError("Duplicate metric name or computation")
        names.add(name)
        formulas.add(signature)
        lines.append(f"        {name!r}: {expression},")
    lines.append("    }")
    return "\n".join(lines) + "\n"


def run_metrics(metrics, rows):
    # Compile only the locally generated source. Never import an archived script or LLM output.
    scope = {"__builtins__": {}, "abs": abs, "min": min, "max": max,
             "ratio": lambda a, b: a / max(abs(b), 1e-8)}
    exec(compile(program(metrics), "<paired-diagnostics>", "exec"), scope)
    measured = [scope["measure"](row) for row in rows]
    result = {}
    for spec in metrics:
        name = spec["name"]
        bins = {"all": []}
        for row, scores in zip(rows, measured, strict=True):
            score = float(scores[name])
            if not math.isfinite(score):
                raise ValueError(f"Non-finite diagnostic {name}")
            bins["all"].append(score)
            if spec["group"] != "all":
                key = spec["group"] + "=" + row[spec["group"]]
                bins.setdefault(key, []).append(score)
        reduce = REDUCERS[spec["reduction"]]
        result[name] = {key: {"n": len(xs), "value": reduce(xs)} for key, xs in bins.items()}
    return result
