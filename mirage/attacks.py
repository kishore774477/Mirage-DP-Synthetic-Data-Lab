"""Attack the synthetic data this project just generated — the thing a marginal-release mechanism's own math
cannot show you, and the thing SDV-style tools generally do not do for you at all.

**Linkage**: for every real row, is there a synthetic row that matches it on every column? An exact match does
not prove the real row was "used" (two unrelated people can share every binned attribute by chance — the whole
point of binning), but an exact-match rate far above what chance alone would produce is still a measurable,
honest signal that the synthesizer is reproducing more than the aggregate structure.

**Singling out**: real rows that are *unique* in the real table (their exact combination of attributes appears
nowhere else) are the ones a re-identification attack would target first, since their presence is a fact about
one specific person. Whether a unique real row's exact combination shows up in the synthetic table at all is
this project's privacy-risk number to watch as epsilon changes.
"""
from __future__ import annotations

import numpy as np

from .data import Table


def _row_keys(table: Table) -> np.ndarray:
    """A single integer per row, encoding every column's value — two rows have the same key iff they agree on
    every column."""
    key = np.zeros(table.n, dtype=np.int64)
    mult = 1
    for j in range(table.codes.shape[1]):
        k = table.codes[:, j].max() + 1
        key = key * k + table.codes[:, j]
        mult *= k
    return key


def chance_match_rate(table: Table) -> float:
    """What an exact-match rate would look like if the synthesizer only reproduced the independent per-column
    marginals and nothing about how they co-occur — the floor a real attack should be compared against, not 0."""
    p = 1.0
    for j in range(table.codes.shape[1]):
        counts = np.bincount(table.codes[:, j])
        probs = counts / counts.sum()
        p *= float((probs ** 2).sum())
    return p


def linkage_attack(real: Table, synth: Table) -> dict:
    """The fraction of real rows with at least one exact match (on every column) in the synthetic table."""
    real_keys = _row_keys(real)
    synth_keys = set(_row_keys(synth).tolist())
    matched = np.array([k in synth_keys for k in real_keys])
    return {"match_rate": round(float(matched.mean()), 4), "n_real": real.n, "n_synth": synth.n,
            "chance_rate": round(chance_match_rate(real), 4)}


def unique_real_rows(real: Table) -> np.ndarray:
    """A boolean mask: which real rows have a combination of attributes that occurs nowhere else in the real
    table — the ones an attacker would most want to single out."""
    keys = _row_keys(real)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return counts[inverse] == 1


def singling_out_attack(real: Table, synth: Table) -> dict:
    unique_mask = unique_real_rows(real)
    if unique_mask.sum() == 0:
        return {"n_unique_real": 0, "exposed_rate": None, "n_real": real.n}
    real_keys = _row_keys(real)[unique_mask]
    synth_keys = set(_row_keys(synth).tolist())
    exposed = np.array([k in synth_keys for k in real_keys])
    return {"n_unique_real": int(unique_mask.sum()), "exposed_rate": round(float(exposed.mean()), 4), "n_real": real.n}


def privacy_report(real: Table, synth: Table) -> dict:
    return {"linkage": linkage_attack(real, synth), "singling_out": singling_out_attack(real, synth)}
