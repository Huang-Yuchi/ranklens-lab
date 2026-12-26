"""Train a small shared network on the same prefix gains as the ridge router."""

from __future__ import annotations

import math

from . import routing


def _layer(matrix, bias):
    """Export one ordinary JSON affine layer. Each row is a single output."""
    return [
        {"weights": row, "intercept": offset}
        for row, offset in zip(matrix.detach().tolist(), bias.detach().tolist(), strict=True)
    ]


def fit_mlp(
    queries: list[dict],
    baseline: list[dict],
    scored: list[dict],
    *,
    depths=(2, 5, 10),
    k: int = 10,
    seed: int = 42,
    hidden: int = 16,
    epochs: int = 120,
    lr: float = 0.01,
    l2: float = 0.001,
) -> dict:
    """Fit a CPU tanh network with one gain output per candidate prefix.

    Pass only calibration data. Training uses full-batch Adam on the mean
    per-query sum of squared errors, plus L2 on both weight matrices. A fixed
    epoch count avoids choosing a checkpoint on test judgments. The returned
    model works directly with routing.predict without importing PyTorch.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(hidden) is not int or not 1 <= hidden <= routing._MAX_HIDDEN:
        raise ValueError(f"hidden must be an integer in [1, {routing._MAX_HIDDEN}]")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not routing._finite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite (at most 1e100)")
    if not routing._finite(l2) or l2 < 0:
        raise ValueError("l2 must be nonnegative and finite (at most 1e100)")

    model, columns, targets = routing._calibration(queries, baseline, scored, depths, k)
    try:
        import torch
    except ImportError as exc:
        raise ImportError("install ranklens-lab[router] to fit an MLP router") from exc

    cpu = dict(dtype=torch.float64, device="cpu")
    x = torch.tensor(columns, **cpu).T
    y = torch.tensor(targets, **cpu).T
    # Keep initialization isolated from the application's global RNG.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    limit = math.sqrt(6 / (x.size(1) + hidden))
    w1 = torch.empty(hidden, x.size(1), **cpu).uniform_(-limit, limit, generator=generator)
    b1 = torch.zeros(hidden, **cpu)
    # Begin at a per-action constant predictor, then learn residuals.
    w2 = torch.zeros(y.size(1), hidden, **cpu)
    b2 = y.mean(dim=0)
    params = [p.requires_grad_() for p in (w1, b1, w2, b2)]
    optimizer = torch.optim.Adam(params, lr=lr)

    def error():
        pred = torch.tanh(x @ w1.T + b1) @ w2.T + b2
        return (pred - y).square().sum(dim=1).mean()

    with torch.enable_grad():
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = error() + l2 * (w1.square().sum() + w2.square().sum())
            if not torch.isfinite(loss):
                raise ValueError("nonfinite MLP loss, check lr and l2")
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        train_error = error().item()
    if not math.isfinite(train_error):
        raise ValueError("nonfinite MLP error, check lr and l2")
    model.update(
        format=routing._MLP_VERSION,
        hidden=_layer(w1, b1),
        heads=_layer(w2, b2),
        training={
            "seed": seed,
            "hidden": hidden,
            "epochs": epochs,
            "lr": lr,
            "l2": l2,
            "mean_query_sse": train_error,
        },
    )
    routing._check_model(model)
    return model
