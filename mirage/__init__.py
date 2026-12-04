"""Mirage: differentially private synthetic tabular data — generated from DP marginals (Laplace mechanism, real
epsilon accounting), then attacked on its own output (linkage, singling-out) alongside the usual fidelity and
utility scores, on one screen.

    from mirage import generate_real, generate, fidelity_report, tstr, privacy_report
    real = generate_real(2000, seed=1)
    synth, model = generate(real, 2000, epsilon_1way=0.5, epsilon_2way=1.0, seed=1)
    model.epsilon_total           # the actual privacy budget spent
    privacy_report(real, synth)   # linkage + singling-out attack results against this synthetic release
"""
from __future__ import annotations

from .attacks import linkage_attack, privacy_report, singling_out_attack
from .data import Table, generate_real
from .fidelity import report as fidelity_report
from .generator import DPModel, fit, generate, sample
from .utility import trtr, tstr

__version__ = "0.1.0"
__all__ = ["DPModel", "Table", "fidelity_report", "fit", "generate", "generate_real", "linkage_attack",
           "privacy_report", "sample", "singling_out_attack", "trtr", "tstr", "__version__"]
