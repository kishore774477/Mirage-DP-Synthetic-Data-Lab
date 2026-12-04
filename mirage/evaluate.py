"""The privacy-utility trade-off, measured across many seeds at a range of epsilon values — the "one screen"
the plan for this day asked for: fidelity, utility and attack resistance together, as epsilon moves.
"""
from __future__ import annotations

import statistics as st
from dataclasses import dataclass

from .attacks import privacy_report
from .data import generate_real
from .fidelity import report as fidelity_report
from .generator import generate
from .utility import evaluate_classifier, train_classifier, tstr

EPSILON_PRESETS = (0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)     # total epsilon = eps_1way + eps_2way, split 1:2


def split_epsilon(total: float) -> tuple:
    """1-way gets a third, 2-way (five edges) gets the rest — the 2-way marginals carry the correlations the
    whole point of this project is to preserve, so they get the bigger share."""
    return total / 3, total * 2 / 3


@dataclass
class EpsilonPoint:
    epsilon_total: float
    fidelity_1way: list
    fidelity_2way: list
    utility_accuracy: list
    singling_out: list
    linkage_match: list

    def to_dict(self) -> dict:
        def stats(xs):
            xs = [x for x in xs if x is not None]
            return {"mean": round(st.mean(xs), 4), "min": round(min(xs), 4), "max": round(max(xs), 4)} if xs else None
        return {"epsilon_total": self.epsilon_total, "fidelity_1way": stats(self.fidelity_1way), "fidelity_2way": stats(self.fidelity_2way),
                "utility_accuracy": stats(self.utility_accuracy), "singling_out": stats(self.singling_out), "linkage_match": stats(self.linkage_match)}


@dataclass
class SweepResult:
    points: list              # EpsilonPoint, one per epsilon value
    baseline_accuracy: float  # train-on-real-test-on-real, the ceiling
    n_seeds: int

    def to_dict(self) -> dict:
        return {"baseline_accuracy": self.baseline_accuracy, "n_seeds": self.n_seeds, "points": [p.to_dict() for p in self.points]}


def sweep(epsilons=EPSILON_PRESETS, n_seeds: int = 8, base_seed: int = 400, n_rows: int = 2000, n_test: int = 500) -> SweepResult:
    by_eps = {eps: EpsilonPoint(eps, [], [], [], [], []) for eps in epsilons}
    baselines = []
    for s in range(n_seeds):
        seed = base_seed + s
        real = generate_real(n_rows, seed=seed)
        real_test = generate_real(n_test, seed=seed + 50_000)
        w, b = train_classifier(real, seed=seed)
        baselines.append(evaluate_classifier(w, b, real_test)["accuracy"])
        for eps in epsilons:
            point = by_eps[eps]
            e1, e2 = split_epsilon(eps)
            synth, _ = generate(real, n_rows, epsilon_1way=e1, epsilon_2way=e2, seed=seed)
            fid = fidelity_report(real, synth)
            util = tstr(synth, real_test, seed=seed)
            priv = privacy_report(real, synth)
            point.fidelity_1way.append(fid["mean_one_way"])
            point.fidelity_2way.append(fid["mean_two_way"])
            point.utility_accuracy.append(util["accuracy"])
            point.singling_out.append(priv["singling_out"]["exposed_rate"])
            point.linkage_match.append(priv["linkage"]["match_rate"])
    return SweepResult([by_eps[eps] for eps in epsilons], round(st.mean(baselines), 4), n_seeds)
