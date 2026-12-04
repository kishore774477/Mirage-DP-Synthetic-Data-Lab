"""A synthetic loan-applicant table: one row per applicant, a mix of categorical and binned-continuous columns
with real correlations between them — age predicts income bracket, income and credit score together predict
default — so there is genuine joint structure for a synthesizer to either capture or lose, and for an attacker
to either recover or fail to.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AGE_BINS = ("18-25", "26-35", "36-50", "51-65", "65+")
INCOME_BINS = ("low", "mid", "high")
CREDIT_BINS = ("poor", "fair", "good", "excellent")
REGIONS = ("north", "south", "east", "west")
EMPLOYMENT = ("salaried", "self-employed", "unemployed")
DEFAULT = ("no", "yes")

# the chain this project's DP synthesizer models: each column conditioned on the one before it
COLUMNS = ("age", "region", "employment", "income", "credit", "defaulted")
DOMAINS = {"age": AGE_BINS, "region": REGIONS, "employment": EMPLOYMENT, "income": INCOME_BINS, "credit": CREDIT_BINS, "defaulted": DEFAULT}


@dataclass
class Table:
    columns: tuple          # column names, in a fixed order
    codes: np.ndarray       # n x len(columns), integer codes into DOMAINS[col]

    @property
    def n(self) -> int:
        return len(self.codes)

    def column(self, name: str) -> np.ndarray:
        return self.codes[:, self.columns.index(name)]

    def to_rows(self, limit: int | None = None) -> list:
        rows = self.codes[:limit] if limit else self.codes
        return [{c: DOMAINS[c][v] for c, v in zip(self.columns, row)} for row in rows]


def _choice(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    """Vectorised categorical sampling: one draw per row of ``probs`` (n x k)."""
    cum = probs.cumsum(axis=1)
    u = rng.random((len(probs), 1))
    return (u > cum).sum(axis=1)


def generate_real(n: int, seed: int) -> Table:
    rng = np.random.default_rng(seed)
    age = rng.integers(0, len(AGE_BINS), n)
    region = rng.integers(0, len(REGIONS), n)

    # employment depends on age: the young and old are less often salaried
    emp_probs = np.array([[0.55, 0.30, 0.15], [0.70, 0.25, 0.05], [0.75, 0.20, 0.05], [0.55, 0.25, 0.20], [0.15, 0.15, 0.70]])
    employment = _choice(rng, emp_probs[age])

    # income depends on age and employment
    base_income = np.array([0.3, 0.6, 0.75, 0.65, 0.2])[age]               # salaried-equivalent income level by age
    emp_shift = np.array([0.0, -0.15, -0.45])[employment]
    level = np.clip(base_income + emp_shift + rng.normal(0, 0.15, n), 0, 1)
    income = np.digitize(level, [0.35, 0.65])                              # -> 0 low, 1 mid, 2 high

    # credit depends on income and age (older + higher income -> better credit, with noise)
    credit_level = np.clip(0.3 * income / 2 + 0.3 * age / (len(AGE_BINS) - 1) + rng.normal(0, 0.2, n), 0, 1)
    credit = np.digitize(credit_level, [0.3, 0.55, 0.75])                  # 0 poor .. 3 excellent

    # default depends on income, credit and employment
    risk = 0.5 - 0.15 * income - 0.2 * credit / 3 + 0.25 * (employment == 2) + rng.normal(0, 0.12, n)
    defaulted = (risk > 0.38).astype(int)

    codes = np.stack([age, region, employment, income, credit, defaulted], axis=1)
    return Table(COLUMNS, codes)


def domain_size(col: str) -> int:
    return len(DOMAINS[col])
