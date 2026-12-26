"""Optional Hugging Face cross-encoder, loaded only on explicit request.

Each example is a (query, positive, negative) triple. We score both documents
with the same encoder and optimize the difference of their relevance logits.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from .learning import Scorer, TextPair, _check_epochs, _examples, _teacher_targets


def _load(source, device, max_length, *, training, use_safetensors):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Transformer support requires the optional dependencies. Install ranklens-lab[neural]."
        ) from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; try device='cpu'")
    if not use_safetensors and tuple(map(int, torch.__version__.split(".")[:2])) < (
        2,
        6,
    ):
        raise ValueError("loading legacy PyTorch weights requires torch >= 2.6")
    local = isinstance(source, Path) or Path(source).is_dir()
    opts = {"local_files_only": local, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(source), **opts)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        str(source), use_safetensors=use_safetensors, output_loading_info=True, **opts
    )
    if not training:
        missing = set(info["missing_keys"]) & set(dict(model.named_parameters()))
        if missing:
            raise ValueError(
                f"checkpoint lacks trained parameters (e.g. {min(missing)}); "
                "train a cross-encoder before scoring"
            )
    if model.config.num_labels not in (1, 2):
        raise ValueError("use a one-logit or binary sequence classification model")
    if tokenizer.pad_token_id is None:
        raise ValueError("the tokenizer needs a pad token for batched scoring")
    if max_length is None:
        max_length = getattr(model.config, "ranklens_max_length", 256)
    if (
        type(max_length) is not int
        or max_length < tokenizer.num_special_tokens_to_add(pair=True) + 2
    ):
        raise ValueError("max_length must leave room for two texts and special tokens")
    limit = min(
        tokenizer.model_max_length,
        getattr(model.config, "max_position_embeddings", tokenizer.model_max_length),
    )
    if max_length > limit:
        raise ValueError(f"max_length exceeds model/tokenizer limit ({limit})")
    model.config.ranklens_max_length = max_length
    return torch, model.to(device), tokenizer


def _logits(model, tokenizer, pairs):
    q, d = zip(*pairs, strict=True)
    batch = tokenizer(
        list(q),
        list(d),
        padding=True,
        truncation=True,
        max_length=model.config.ranklens_max_length,
        return_tensors="pt",
    )
    logits = model(**batch.to(model.device)).logits
    if logits.shape[1] == 1:
        return logits[:, 0]
    # For a binary head we expect label 1 = relevant. This is the log odds.
    return logits[:, 1] - logits[:, 0]


def _check_batch_size(batch_size):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")


def train(
    pairs: Sequence[Mapping[str, object]],
    output: Path,
    *,
    base_model: str | Path,
    epochs: int = 1,
    seed: int = 42,
    batch_size: int = 4,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    device: str = "auto",
    teacher: Scorer | None = None,
    teacher_weight: float = 0.5,
    temperature: float = 2.0,
    use_safetensors: bool = True,
) -> dict:
    """Fine-tune all parameters. The output directory must be empty or absent.

    Teacher scores are obtained once before training. Batch size counts triples,
    so a forward pass contains twice that many query/document pairs.
    """
    _check_epochs(epochs, learning_rate)
    _check_batch_size(batch_size)
    rows = _examples(pairs)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"choose a new or empty model directory: {output}")
    targets = _teacher_targets(rows, teacher, teacher_weight, temperature)
    try:
        import torch
    except ImportError as exc:
        raise ImportError("install ranklens-lab[neural] to train a Transformer") from exc

    # Seed before the head is created when starting from a bare encoder.
    torch.manual_seed(seed)
    _, model, tokenizer = _load(
        base_model, device, max_length, training=True, use_safetensors=use_safetensors
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    order = list(range(len(rows)))
    rng = random.Random(seed)
    losses = []
    model.train()
    for _ in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(rows), batch_size):
            ids = order[start : start + batch_size]
            texts = []
            for i in ids:
                query, positive, negative = rows[i]
                texts.extend(((query, positive), (query, negative)))
            optimizer.zero_grad(set_to_none=True)
            logits = _logits(model, tokenizer, texts)
            margin = logits[::2] - logits[1::2]
            loss = torch.nn.functional.softplus(-margin).mean()
            if targets is not None:
                soft = margin.new_tensor([targets[i] for i in ids])
                kd = torch.nn.functional.binary_cross_entropy_with_logits(
                    margin / temperature, soft
                )
                loss = (1 - teacher_weight) * loss + teacher_weight * temperature**2 * kd
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError("nonfinite neural loss; check input and learning rate")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += value * len(ids)
        losses.append(total / len(rows))
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    return {
        "backend": "neural",
        "pairs": len(rows),
        "epochs": epochs,
        "device": str(model.device),
        "distilled": targets is not None,
        "first_epoch_loss": losses[0],
        "last_epoch_loss": losses[-1],
    }


def load_scorer(
    path: str | Path,
    *,
    batch_size: int = 16,
    max_length: int | None = None,
    device: str = "auto",
    use_safetensors: bool = True,
) -> Scorer:
    """Open a trained local checkpoint or an explicit Hub ID and score in order."""
    _check_batch_size(batch_size)
    torch, model, tokenizer = _load(
        path, device, max_length, training=False, use_safetensors=use_safetensors
    )
    model.eval()

    @torch.inference_mode()
    def score(pairs: list[TextPair]) -> list[float]:
        result = []
        for start in range(0, len(pairs), batch_size):
            logits = _logits(model, tokenizer, pairs[start : start + batch_size])
            result.extend(logits.cpu().tolist())
        if not all(math.isfinite(x) for x in result):
            raise ValueError("cross-encoder returned a nonfinite score")
        return result

    return score
