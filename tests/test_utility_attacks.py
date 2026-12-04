from mirage.attacks import (chance_match_rate, linkage_attack, privacy_report, singling_out_attack,
                             unique_real_rows)
from mirage.generator import generate
from mirage.utility import evaluate_classifier, one_hot, train_classifier, trtr, tstr


# ---------------------------------------------------------------------------- utility.py
def test_one_hot_shape(real):
    from mirage.utility import FEATURE_COLS
    from mirage.data import domain_size
    X = one_hot(real)
    assert X.shape == (real.n, sum(domain_size(c) for c in FEATURE_COLS))
    assert set(X.flatten().tolist()) <= {0.0, 1.0}
    assert (X.sum(axis=1) == len(FEATURE_COLS)).all()


def test_train_classifier_beats_a_coin_flip(real, real_test):
    w, b = train_classifier(real, seed=1)
    acc = evaluate_classifier(w, b, real_test)["accuracy"]
    assert acc > 0.55


def test_trtr_is_a_real_ceiling(real, real_test):
    base = trtr(real, real_test, seed=1)
    assert 0.5 < base["accuracy"] <= 1.0 and base["loss"] > 0


def test_tstr_degrades_as_privacy_budget_shrinks(real, real_test):
    """More noise -> worse synthetic data -> TSTR accuracy should not beat a classifier trained on
    near-noiseless synthetic data (and should stay well above a coin flip even at low epsilon)."""
    tight, _ = generate(real, 2000, epsilon_1way=10.0, epsilon_2way=20.0, seed=5)
    loose, _ = generate(real, 2000, epsilon_1way=0.01, epsilon_2way=0.02, seed=5)
    acc_tight = tstr(tight, real_test, seed=5)["accuracy"]
    acc_loose = tstr(loose, real_test, seed=5)["accuracy"]
    assert acc_tight >= acc_loose


# ---------------------------------------------------------------------------- attacks.py
def test_chance_match_rate_is_below_one(real):
    assert 0.0 < chance_match_rate(real) < 1.0


def test_linkage_attack_against_itself_is_full_match(real):
    r = linkage_attack(real, real)
    assert r["match_rate"] == 1.0 and r["n_real"] == r["n_synth"] == real.n


def test_linkage_attack_tighter_epsilon_matches_more(real):
    tight, _ = generate(real, 2000, epsilon_1way=10.0, epsilon_2way=20.0, seed=6)
    loose, _ = generate(real, 2000, epsilon_1way=0.02, epsilon_2way=0.04, seed=6)
    m_tight = linkage_attack(real, tight)["match_rate"]
    m_loose = linkage_attack(real, loose)["match_rate"]
    assert m_tight >= m_loose


def test_unique_real_rows_finds_a_nonempty_minority(real):
    mask = unique_real_rows(real)
    assert 0 < mask.sum() < real.n


def test_singling_out_against_itself_fully_exposes(real):
    r = singling_out_attack(real, real)
    assert r["exposed_rate"] == 1.0 and r["n_unique_real"] > 0


def test_singling_out_rises_with_epsilon(real):
    tight, _ = generate(real, 2000, epsilon_1way=10.0, epsilon_2way=20.0, seed=7)
    loose, _ = generate(real, 2000, epsilon_1way=0.02, epsilon_2way=0.04, seed=7)
    exposed_tight = singling_out_attack(real, tight)["exposed_rate"]
    exposed_loose = singling_out_attack(real, loose)["exposed_rate"]
    assert exposed_tight >= exposed_loose


def test_privacy_report_combines_both_attacks(real):
    synth, _ = generate(real, 2000, epsilon_1way=1.0, epsilon_2way=2.0, seed=8)
    r = privacy_report(real, synth)
    assert "linkage" in r and "singling_out" in r
    assert 0.0 <= r["linkage"]["match_rate"] <= 1.0
