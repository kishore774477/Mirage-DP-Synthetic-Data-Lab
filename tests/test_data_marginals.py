import numpy as np
import pytest

from mirage.data import COLUMNS, domain_size, generate_real
from mirage.marginals import (conditional_from_2way, laplace_marginal_1way, laplace_marginal_2way,
                               true_counts_1way, true_counts_2way)


# ---------------------------------------------------------------------------- data.py
def test_generate_real_shape_and_domains(real):
    assert real.n == 2000 and real.codes.shape == (2000, len(COLUMNS))
    for c in COLUMNS:
        col = real.column(c)
        assert col.min() >= 0 and col.max() < domain_size(c)


def test_generate_real_is_reproducible():
    a, b = generate_real(500, seed=7), generate_real(500, seed=7)
    assert np.array_equal(a.codes, b.codes)
    c = generate_real(500, seed=8)
    assert not np.array_equal(a.codes, c.codes)


def test_label_is_roughly_balanced(real):
    rate = real.column("defaulted").mean()
    assert 0.40 <= rate <= 0.60


def test_to_rows_uses_real_category_names(real):
    rows = real.to_rows(limit=5)
    assert len(rows) == 5
    assert rows[0]["age"] in ("18-25", "26-35", "36-50", "51-65", "65+")
    assert rows[0]["defaulted"] in ("no", "yes")


def test_joint_structure_age_predicts_employment(real):
    """Not an independence check — the generator wires age into employment, so a chi-square-style signal
    (crude: compare unemployment rate for the youngest vs the middle age band) should show up."""
    age, emp = real.column("age"), real.column("employment")
    young_unemp = (emp[age == 0] == 2).mean()
    mid_unemp = (emp[age == 2] == 2).mean()
    assert young_unemp > mid_unemp


# ---------------------------------------------------------------------------- marginals.py
def test_true_counts_sum_to_n(real):
    for c in COLUMNS:
        assert true_counts_1way(real, c).sum() == real.n
    assert true_counts_2way(real, "age", "region").sum() == real.n


def test_laplace_noise_scales_with_epsilon(real):
    """Mean absolute error between noisy and true counts should shrink as epsilon grows -- the whole point of
    the mechanism."""
    rng = np.random.default_rng(0)
    errs = {}
    for eps in (0.01, 1.0, 100.0):
        m = laplace_marginal_1way(real, "age", eps, rng)
        errs[eps] = np.abs(m.counts - true_counts_1way(real, "age")).mean()
    assert errs[0.01] > errs[1.0] > errs[100.0]
    assert errs[100.0] < 1.0


def test_marginal_probs_are_a_valid_distribution(real):
    rng = np.random.default_rng(0)
    m = laplace_marginal_1way(real, "credit", 0.01, rng)   # heavy noise, can go negative
    p = m.probs()
    assert p.min() >= 0 and p.sum() == pytest.approx(1.0, abs=1e-9)


def test_2way_marginal_shape_and_conditional(real):
    rng = np.random.default_rng(0)
    m = laplace_marginal_2way(real, "age", "region", 5.0, rng)
    assert m.shape == (domain_size("age"), domain_size("region"))
    cond = conditional_from_2way(m, given_value=0)
    assert cond.shape == (domain_size("region"),) and cond.sum() == pytest.approx(1.0, abs=1e-9)


def test_conditional_falls_back_to_uniform_when_row_collapses():
    from mirage.marginals import Marginal
    m = Marginal(("a", "b"), (2, 3), np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]), epsilon=1.0, n=10)
    cond = conditional_from_2way(m, given_value=0)
    assert cond == pytest.approx([1 / 3, 1 / 3, 1 / 3])
