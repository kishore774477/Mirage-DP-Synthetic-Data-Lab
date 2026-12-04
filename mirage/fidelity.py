"""Fidelity: does the synthetic data's own distribution look like the real one's — not whether any synthesis
mechanism was fair about it, just whether the shapes match. Total variation distance (half the L1 distance
between two probability vectors) is 0 for identical distributions and 1 for two that share no mass at all.
"""
from __future__ import annotations

import numpy as np

from .data import COLUMNS, Table, domain_size


def empirical_probs(table: Table, col: str) -> np.ndarray:
    counts = np.bincount(table.column(col), minlength=domain_size(col)).astype(float)
    return counts / counts.sum()


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def marginal_tvd(real: Table, synth: Table, col: str) -> float:
    return total_variation(empirical_probs(real, col), empirical_probs(synth, col))


def pairwise_tvd(real: Table, synth: Table, col_a: str, col_b: str) -> float:
    ka, kb = domain_size(col_a), domain_size(col_b)

    def joint(t):
        idx = t.column(col_a) * kb + t.column(col_b)
        c = np.bincount(idx, minlength=ka * kb).astype(float)
        return c / c.sum()
    return total_variation(joint(real), joint(synth))


def report(real: Table, synth: Table, chain: tuple = COLUMNS) -> dict:
    ones = {c: round(marginal_tvd(real, synth, c), 4) for c in chain}
    pairs = {f"{chain[i]}-{chain[i + 1]}": round(pairwise_tvd(real, synth, chain[i], chain[i + 1]), 4) for i in range(len(chain) - 1)}
    return {"one_way_tvd": ones, "two_way_tvd": pairs, "mean_one_way": round(float(np.mean(list(ones.values()))), 4),
            "mean_two_way": round(float(np.mean(list(pairs.values()))), 4)}
