import pytest

from mirage.data import COLUMNS, domain_size
from mirage.fidelity import marginal_tvd, pairwise_tvd, report, total_variation
from mirage.generator import CHAIN, fit, generate, sample


# ---------------------------------------------------------------------------- generator.py
def test_fit_rejects_nonpositive_budgets(real):
    with pytest.raises(ValueError):
        fit(real, epsilon_1way=0, epsilon_2way=1.0, seed=1)
    with pytest.raises(ValueError):
        fit(real, epsilon_1way=1.0, epsilon_2way=-1.0, seed=1)


def test_fit_splits_2way_budget_evenly_across_edges(real):
    model = fit(real, epsilon_1way=0.3, epsilon_2way=1.2, seed=1)
    n_edges = len(CHAIN) - 1
    assert len(model.edges) == n_edges
    for e in model.edges:
        assert e.epsilon == pytest.approx(1.2 / n_edges)
    assert model.epsilon_total == pytest.approx(0.3 + 1.2)


def test_sample_shape_and_domain(real):
    model = fit(real, epsilon_1way=1.0, epsilon_2way=2.0, seed=1)
    synth = sample(model, n=1000, seed=2)
    assert synth.n == 1000 and synth.columns == CHAIN
    for c in CHAIN:
        col = synth.column(c)
        assert col.min() >= 0 and col.max() < domain_size(c)


def test_generate_is_reproducible_given_same_seed(real):
    a, _ = generate(real, 500, epsilon_1way=1.0, epsilon_2way=2.0, seed=3)
    b, _ = generate(real, 500, epsilon_1way=1.0, epsilon_2way=2.0, seed=3)
    assert (a.codes == b.codes).all()


def test_higher_epsilon_gives_closer_fidelity(real):
    """The core claim of the whole project, checked directly: more budget, less noise, closer distribution."""
    loose, _ = generate(real, 2000, epsilon_1way=0.01, epsilon_2way=0.02, seed=11)
    tight, _ = generate(real, 2000, epsilon_1way=10.0, epsilon_2way=20.0, seed=11)
    loose_tvd = report(real, loose)["mean_one_way"]
    tight_tvd = report(real, tight)["mean_one_way"]
    assert tight_tvd < loose_tvd


# ---------------------------------------------------------------------------- fidelity.py
def test_total_variation_identical_is_zero():
    import numpy as np
    p = np.array([0.2, 0.3, 0.5])
    assert total_variation(p, p) == 0.0


def test_total_variation_disjoint_is_one():
    import numpy as np
    p, q = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert total_variation(p, q) == 1.0


def test_marginal_tvd_zero_for_identical_table(real):
    assert marginal_tvd(real, real, "age") == 0.0
    assert pairwise_tvd(real, real, "age", "region") == 0.0


def test_report_shape(real):
    synth, _ = generate(real, 2000, epsilon_1way=1.0, epsilon_2way=2.0, seed=4)
    r = report(real, synth)
    assert set(r["one_way_tvd"]) == set(COLUMNS)
    assert set(r["two_way_tvd"]) == {f"{CHAIN[i]}-{CHAIN[i + 1]}" for i in range(len(CHAIN) - 1)}
    assert 0.0 <= r["mean_one_way"] <= 1.0 and 0.0 <= r["mean_two_way"] <= 1.0
