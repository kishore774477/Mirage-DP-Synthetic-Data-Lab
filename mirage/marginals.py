"""Differentially private marginals: the only thing in this project that ever touches the real data.

Everything downstream (the synthesizer, the fidelity score, the utility classifier) is built from these noised
counts alone — none of it ever looks at a real row again. Under the usual "add or remove one record" neighbouring
relation, a full histogram over one column (or one pair of columns) has L1 sensitivity exactly 1: one record
changes exactly one cell's count by 1. The Laplace mechanism with scale ``1/epsilon`` applied to the *whole*
count vector therefore gives epsilon-DP for that one release — not per-cell, per-release. Releasing several
marginals is several such releases, composed by ordinary sequential composition (total epsilon = the sum),
which is the simple, provable bound this project uses — not the tighter (and harder to get right) advanced or
zCDP composition a production system would reach for.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Table, domain_size


@dataclass
class Marginal:
    cols: tuple          # one column name, or two
    shape: tuple         # the domain sizes, in the same order as cols
    counts: np.ndarray   # noised, non-negative, NOT yet normalised to probabilities
    epsilon: float       # the privacy budget actually spent releasing this one marginal
    n: int               # the true row count the noisy counts should sum close to

    def probs(self) -> np.ndarray:
        """Non-negative, sums to 1 — a noisy count vector can go negative or sum to something other than
        ``n`` once clipped, so this is the only place that happens, kept apart from the noisy counts themselves
        (which are the actual private release, worth keeping intact for inspection)."""
        c = np.clip(self.counts, 0.0, None)
        total = c.sum()
        return c / total if total > 0 else np.full_like(c, 1.0 / c.size)


def true_counts_1way(table: Table, col: str) -> np.ndarray:
    k = domain_size(col)
    return np.bincount(table.column(col), minlength=k).astype(float)


def true_counts_2way(table: Table, col_a: str, col_b: str) -> np.ndarray:
    ka, kb = domain_size(col_a), domain_size(col_b)
    idx = table.column(col_a) * kb + table.column(col_b)
    return np.bincount(idx, minlength=ka * kb).astype(float).reshape(ka, kb)


def laplace_marginal_1way(table: Table, col: str, epsilon: float, rng: np.random.Generator) -> Marginal:
    """Sensitivity 1 (add/remove one record moves exactly one cell by 1) -> Laplace(scale=1/epsilon) added to
    every cell, once, releases the whole histogram at a total cost of ``epsilon``."""
    counts = true_counts_1way(table, col)
    noisy = counts + rng.laplace(0, 1.0 / epsilon, counts.shape)
    return Marginal((col,), counts.shape, noisy, epsilon, table.n)


def laplace_marginal_2way(table: Table, col_a: str, col_b: str, epsilon: float, rng: np.random.Generator) -> Marginal:
    counts = true_counts_2way(table, col_a, col_b)
    noisy = counts + rng.laplace(0, 1.0 / epsilon, counts.shape)
    return Marginal((col_a, col_b), counts.shape, noisy, epsilon, table.n)


def conditional_from_2way(m: Marginal, given_value: int) -> np.ndarray:
    """``P(col_b | col_a = given_value)`` from a noisy 2-way marginal — one row of the (clipped, renormalised)
    joint table, falling back to uniform if that row's noisy mass collapsed to ~0."""
    joint = np.clip(m.counts, 0.0, None)
    row = joint[given_value]
    total = row.sum()
    return row / total if total > 0 else np.full(m.shape[1], 1.0 / m.shape[1])
