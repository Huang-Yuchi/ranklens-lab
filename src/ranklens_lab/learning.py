"""Small, inspectable reranker with no runtime dependencies.

The score is a linear combination of lexical features. Training depends on
score differences, so there is no intercept and raw scores are not probabilities.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import tempfile
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path

TextPair = tuple[str, str]
Scorer = Callable[[list[TextPair]], list[float]]
Example = tuple[str, str, str]
_VERSION = "ranklens_lab.linear.v1"
_NAMES = (
    "term_coverage",
    "term_jaccard",
    "term_bigram_coverage",
    "character_trigram_dice",
    "contains_query",
    "numeric_coverage",
    "missing_number",
    "negation_mismatch",
    "length_ratio",
)

# Use individual CJK characters to avoid treating an entire sentence as a word.
_CJK = re.compile(r"([\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af])")
_WORD = re.compile(r"\w+")
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
_NEGATION = re.compile(
    r"\b(?:no|not|without|except|exclude|excluding|never|cannot)\b|n['’]t\b|不|没|无|非|除外|禁止"
)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _coverage(left: set, right: set) -> float:
    return len(left & right) / len(left) if left else 0.0


def _trigrams(text: str) -> set[str]:
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _features(query: str, document: str) -> tuple[float, ...]:
    q, d = _normalize(query), _normalize(document)
    q_words, d_words = (_WORD.findall(_CJK.sub(r" \1 ", s)) for s in (q, d))
    q_terms, d_terms = set(q_words), set(d_words)
    q_grams, d_grams = _trigrams(q), _trigrams(d)
    q_nums, d_nums = set(_NUMBER.findall(q)), set(_NUMBER.findall(d))
    return (
        _coverage(q_terms, d_terms),
        len(q_terms & d_terms) / max(1, len(q_terms | d_terms)),
        _coverage(set(pairwise(q_words)), set(pairwise(d_words))),
        2 * len(q_grams & d_grams) / max(1, len(q_grams) + len(d_grams)),
        float(bool(q) and q in d),
        _coverage(q_nums, d_nums),
        float(bool(q_nums - d_nums)),
        float(bool(_NEGATION.search(q)) != bool(_NEGATION.search(d))),
        min(len(q), len(d)) / max(1, len(q), len(d)),
    )


def _examples(pairs: Sequence[Mapping[str, object]]) -> list[Example]:
    """Validate the shared input contract before training or loading a large model."""
    examples = []
    for i, row in enumerate(pairs, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"pair {i} must be an object")
        q, p, n = (row.get(k) for k in ("query", "positive", "negative"))
        for key, text in (("query", q), ("positive", p), ("negative", n)):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"pair {i} needs nonempty {key} text")
        if p.strip() == n.strip() or (
            row.get("positive_id") is not None and row["positive_id"] == row.get("negative_id")
        ):
            raise ValueError(f"pair {i} has the same positive and negative")
        examples.append((q, p, n))
    if not examples:
        raise ValueError("no training pairs; check judgments and negative mining settings")
    return examples


def _check_epochs(epochs: int, learning_rate: float) -> None:
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")


def _sigmoid(x: float) -> float:
    z = math.exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


def _teacher_targets(
    rows: list[Example],
    teacher: Scorer | None,
    teacher_weight: float,
    temperature: float,
) -> list[float] | None:
    if not 0 <= teacher_weight <= 1:
        raise ValueError("teacher_weight must be between 0 and 1")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    if teacher is None or teacher_weight == 0:
        return None
    targets = []
    for start in range(0, len(rows), 128):
        inputs = [(q, d) for q, p, n in rows[start : start + 128] for d in (p, n)]
        scores = teacher(inputs)
        if len(scores) != len(inputs) or not all(math.isfinite(s) for s in scores):
            raise ValueError("teacher must return one finite score per input pair")
        for i in range(0, len(scores), 2):
            targets.append(_sigmoid((scores[i] - scores[i + 1]) / temperature))
    return targets


def _dot(weights: list[float], vector: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(weights, vector, strict=True))


def _save(path: Path, weights: list[float]) -> None:
    if not all(-1e100 <= w <= 1e100 for w in weights):
        raise ValueError("training produced unstable weights; lower the learning rate")
    payload = {
        "format": _VERSION,
        "weights": dict(zip(_NAMES, weights, strict=True)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        Path(name).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def train(
    pairs: Sequence[Mapping[str, object]],
    output: Path,
    *,
    epochs: int = 20,
    seed: int = 42,
    learning_rate: float = 0.05,
    l2: float = 0.001,
    teacher: Scorer | None = None,
    teacher_weight: float = 0.5,
    temperature: float = 2.0,
) -> dict:
    """Fit pairwise logistic ranking with shuffled SGD and save a JSON checkpoint.

    A teacher can supply soft pairwise targets. The distillation term uses a
    temperature-scaled binary cross entropy weighted by temperature squared.
    """
    _check_epochs(epochs, learning_rate)
    if l2 < 0 or not math.isfinite(l2):
        raise ValueError("l2 must be nonnegative and finite")
    rows = _examples(pairs)
    targets = _teacher_targets(rows, teacher, teacher_weight, temperature)
    vectors = [
        tuple(a - b for a, b in zip(_features(q, p), _features(q, n), strict=True))
        for q, p, n in rows
    ]
    weights = [0.0] * len(_NAMES)
    order = list(range(len(rows)))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            x = vectors[i]
            margin = _dot(weights, x)
            grad = _sigmoid(margin) - 1
            if targets is not None:
                soft_grad = temperature * (_sigmoid(margin / temperature) - targets[i])
                grad = (1 - teacher_weight) * grad + teacher_weight * soft_grad
            for j, value in enumerate(x):
                weights[j] -= learning_rate * (grad * value + l2 * weights[j])
    margins = [_dot(weights, vec) for vec in vectors]
    # Report hard-label loss on the training set for both ordinary and distilled fits.
    loss = sum(max(0, -m) + math.log1p(math.exp(-abs(m))) for m in margins) / len(rows)
    _save(Path(output), weights)
    return {
        "backend": "linear",
        "pairs": len(rows),
        "epochs": epochs,
        "distilled": targets is not None,
        "initial_loss": math.log(2),
        "final_loss": loss,
        "train_pair_accuracy": sum(m > 0 for m in margins) / len(rows),
    }


def load_scorer(path: Path) -> Scorer:
    """Load a local linear file or lazily open a local Transformer directory."""
    path = Path(path)
    if path.is_dir():
        from .neural import load_scorer as load_neural

        return load_neural(path)
    model = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(model, dict) or model.get("format") != _VERSION:
        raise ValueError(f"unrecognized linear model format in {path}")
    values = model.get("weights")
    if not isinstance(values, dict) or set(values) != set(_NAMES):
        raise ValueError(f"invalid feature set in {path}")
    weights = []
    for name in _NAMES:
        weight = values[name]
        if type(weight) not in (float, int) or not -1e100 <= weight <= 1e100:
            raise ValueError(f"invalid weight for {name} in {path}")
        weights.append(float(weight))

    def score(pairs: list[TextPair]) -> list[float]:
        return [_dot(weights, _features(q, d)) for q, d in pairs]

    return score
