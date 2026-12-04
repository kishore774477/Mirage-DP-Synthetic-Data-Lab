"""The synthesizer: a fixed Markov chain over the table's columns, built entirely from DP marginals.

The chain's order (which column conditions on which) is fixed in advance — ``age -> region -> employment ->
income -> credit -> defaulted`` — not learned from the data. A system that instead picked the dependency
structure by measuring mutual information on the real data (as PrivBayes does) would have to spend privacy
budget on that choice too, usually via the exponential mechanism; skipping that step keeps this simpler at the
cost of a structure that cannot adapt to data it has never been allowed to look at.

Given the chain's noisy 1-way marginal for the first column and noisy 2-way marginals for every adjacent pair,
sampling one synthetic row is: draw column 1 from its 1-way marginal, then draw every later column from the
conditional distribution implied by the noisy 2-way marginal with its predecessor — the usual chain-rule
factorisation of a joint distribution, just built from noisy pieces instead of exact ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import COLUMNS, Table, domain_size
from .marginals import Marginal, conditional_from_2way, laplace_marginal_1way, laplace_marginal_2way

CHAIN = COLUMNS    # age -> region -> employment -> income -> credit -> defaulted


@dataclass
class DPModel:
    chain: tuple
    first: Marginal               # the 1-way marginal of chain[0]
    edges: list                   # Marginal, one per (chain[i], chain[i+1])
    epsilon_1way: float
    epsilon_2way_total: float

    @property
    def epsilon_total(self) -> float:
        return self.epsilon_1way + self.epsilon_2way_total


def fit(table: Table, epsilon_1way: float, epsilon_2way: float, seed: int, chain: tuple = CHAIN) -> DPModel:
    """``epsilon_1way`` is spent once, on the first column's marginal. ``epsilon_2way`` is the *total* budget
    for every adjacent pair in the chain, split evenly across the ``len(chain) - 1`` edges — more edges, less
    budget (and so more noise) each, which is exactly the privacy-utility trade-off this project's sweep is
    built to show."""
    if epsilon_1way <= 0 or epsilon_2way <= 0:
        raise ValueError("epsilon budgets must be positive")
    rng = np.random.default_rng(seed)
    first = laplace_marginal_1way(table, chain[0], epsilon_1way, rng)
    n_edges = len(chain) - 1
    eps_per_edge = epsilon_2way / n_edges
    edges = [laplace_marginal_2way(table, chain[i], chain[i + 1], eps_per_edge, rng) for i in range(n_edges)]
    return DPModel(chain, first, edges, epsilon_1way, epsilon_2way)


def sample(model: DPModel, n: int, seed: int) -> Table:
    rng = np.random.default_rng(seed)
    codes = np.empty((n, len(model.chain)), dtype=int)
    codes[:, 0] = _draw(rng, model.first.probs(), n)
    for i, edge in enumerate(model.edges):
        prev = codes[:, i]
        k_next = domain_size(model.chain[i + 1])
        out = np.empty(n, dtype=int)
        for v in np.unique(prev):
            mask = prev == v
            cond = conditional_from_2way(edge, v)
            out[mask] = _draw(rng, cond, mask.sum())
        codes[:, i + 1] = out
    return Table(model.chain, codes)


def _draw(rng: np.random.Generator, probs: np.ndarray, n: int) -> np.ndarray:
    cum = np.cumsum(probs)
    u = rng.random(n)
    return np.searchsorted(cum, u, side="right").clip(0, len(probs) - 1)


def generate(table: Table, n: int, epsilon_1way: float, epsilon_2way: float, seed: int, chain: tuple = CHAIN) -> tuple:
    model = fit(table, epsilon_1way, epsilon_2way, seed, chain)
    return sample(model, n, seed + 1), model
