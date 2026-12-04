"""Utility: train a classifier on the synthetic data, test it on *real*, held-out data (TSTR — "train on
synthetic, test on real" — the standard way to ask "is this synthetic data actually useful for the job the real
data would have been used for", as opposed to fidelity, which only asks whether the shapes match). A logistic
regression over one-hot features, trained by hand-derived gradient descent, same as the rest of this series.
"""
from __future__ import annotations

import numpy as np

from .data import Table, domain_size

FEATURE_COLS = ("age", "region", "employment", "income", "credit")
TARGET_COL = "defaulted"


def one_hot(table: Table, cols: tuple = FEATURE_COLS) -> np.ndarray:
    blocks = []
    for c in cols:
        k = domain_size(c)
        col = table.column(c)
        b = np.zeros((table.n, k))
        b[np.arange(table.n), col] = 1.0
        blocks.append(b)
    return np.concatenate(blocks, axis=1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_classifier(table: Table, steps: int = 400, lr: float = 0.3, seed: int = 0) -> tuple:
    X = one_hot(table)
    y = table.column(TARGET_COL).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.05, X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(steps):
        p = _sigmoid(X @ w + b)
        grad = p - y
        w -= lr * (X.T @ grad) / n
        b -= lr * grad.mean()
    return w, b


def evaluate_classifier(w: np.ndarray, b: float, table: Table) -> dict:
    X = one_hot(table)
    y = table.column(TARGET_COL).astype(float)
    p = _sigmoid(X @ w + b)
    pred = (p >= 0.5).astype(float)
    acc = float((pred == y).mean())
    eps = 1e-9
    loss = float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean())
    return {"accuracy": round(acc, 4), "loss": round(loss, 4)}


def tstr(synth: Table, real_test: Table, steps: int = 400, lr: float = 0.3, seed: int = 0) -> dict:
    """Train on synthetic, test on real — the headline utility number."""
    w, b = train_classifier(synth, steps, lr, seed)
    return evaluate_classifier(w, b, real_test)


def trtr(real_train: Table, real_test: Table, steps: int = 400, lr: float = 0.3, seed: int = 0) -> dict:
    """Train on real, test on real — the ceiling TSTR is being compared against."""
    w, b = train_classifier(real_train, steps, lr, seed)
    return evaluate_classifier(w, b, real_test)
