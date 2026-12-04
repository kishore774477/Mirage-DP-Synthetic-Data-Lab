import pytest
from fastapi.testclient import TestClient

from mirage import server
from mirage.cli import main
from mirage.evaluate import EPSILON_PRESETS, split_epsilon, sweep


# ---------------------------------------------------------------------------- evaluate.py
def test_split_epsilon_is_a_third_two_thirds():
    e1, e2 = split_epsilon(3.0)
    assert e1 == pytest.approx(1.0) and e2 == pytest.approx(2.0)
    assert e1 + e2 == pytest.approx(3.0)


def test_sweep_shape(real):
    s = sweep(epsilons=(0.1, 1.0, 10.0), n_seeds=3, base_seed=900).to_dict()
    assert s["n_seeds"] == 3 and len(s["points"]) == 3
    assert [p["epsilon_total"] for p in s["points"]] == [0.1, 1.0, 10.0]
    for p in s["points"]:
        for key in ("fidelity_1way", "fidelity_2way", "utility_accuracy", "singling_out", "linkage_match"):
            assert p[key] is not None and "mean" in p[key] and "min" in p[key] and "max" in p[key]
    assert 0.5 <= s["baseline_accuracy"] <= 1.0


def test_sweep_shows_the_expected_monotonic_trend_on_held_out_seeds():
    """The claim this project makes, checked on seeds distinct from any used while building it."""
    s = sweep(epsilons=EPSILON_PRESETS, n_seeds=6, base_seed=7000).to_dict()
    pts = s["points"]
    assert pts[0]["fidelity_1way"]["mean"] > pts[-1]["fidelity_1way"]["mean"]
    assert pts[0]["fidelity_2way"]["mean"] > pts[-1]["fidelity_2way"]["mean"]
    assert pts[0]["singling_out"]["mean"] <= pts[-1]["singling_out"]["mean"]
    assert pts[-1]["utility_accuracy"]["mean"] > pts[0]["utility_accuracy"]["mean"]
    assert pts[-1]["utility_accuracy"]["mean"] <= s["baseline_accuracy"] + 0.05


# ---------------------------------------------------------------------------- API
@pytest.fixture()
def client():
    app = server.create_app(precompute=False)
    with TestClient(app) as c:
        yield c


def test_meta(client):
    m = client.get("/api/meta").json()
    assert m["n_rows"] == 2000 and m["n_test"] == 500 and m["sweeps_ready"] is False
    assert len(m["columns"]) == 6 and 0.5 <= m["baseline_accuracy"] <= 1.0
    assert list(m["epsilon_presets"]) == list(EPSILON_PRESETS)


def test_result_available_after_startup(client):
    r = client.get("/api/result").json()
    assert r["epsilon_requested"] == 1.0 and "fidelity" in r and "utility" in r and "privacy" in r


def test_sample_real_and_synth(client):
    real_rows = client.get("/api/sample", params={"which": "real", "limit": 7}).json()
    synth_rows = client.get("/api/sample", params={"which": "synth", "limit": 7}).json()
    assert len(real_rows) == 7 and len(synth_rows) == 7
    assert set(real_rows[0]) == {"age", "region", "employment", "income", "credit", "defaulted"}


def test_sample_bad_which_is_400(client):
    assert client.get("/api/sample", params={"which": "bogus"}).status_code == 400


def test_generate_changes_the_result(client):
    before = client.get("/api/result").json()["epsilon_total"]
    r = client.post("/api/generate", json={"epsilon": 0.1, "seed": 1}).json()
    assert r["epsilon_requested"] == 0.1 and r["epsilon_total"] != before


def test_generate_rejects_bad_epsilon(client):
    assert client.post("/api/generate", json={"epsilon": 0.0, "seed": 1}).status_code == 400
    assert client.post("/api/generate", json={"epsilon": 5000, "seed": 1}).status_code == 400


def test_reset_rebuilds_with_a_new_seed(client):
    r = client.post("/api/reset", params={"seed": 42}).json()
    assert r["seed"] == 42
    assert client.get("/api/meta").json()["seed"] == 42


def test_sweep_get_and_post(client):
    assert client.get("/api/sweep").json() == {"sweep": None, "computing": False}
    r = client.post("/api/sweep", params={"n_seeds": 2})
    assert r.status_code == 200 and r.json()["n_seeds"] == 2
    assert client.get("/api/sweep").json()["sweep"]["n_seeds"] == 2


def test_sweep_rejects_bad_n_seeds(client):
    assert client.post("/api/sweep", params={"n_seeds": 1}).status_code == 400
    assert client.post("/api/sweep", params={"n_seeds": 31}).status_code == 400


def test_dashboard_is_served(client):
    assert "Mirage" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_background_precompute_eventually_fills_the_sweep():
    import time
    app = server.create_app(precompute=True)
    with TestClient(app) as c:
        deadline = time.time() + 90
        ready = False
        while time.time() < deadline:
            if c.get("/api/meta").json()["sweeps_ready"]:
                ready = True
                break
            time.sleep(1)
        assert ready
        assert c.get("/api/sweep").json()["sweep"]["n_seeds"] == 6


# ---------------------------------------------------------------------------- CLI
def test_cli_generate(capsys):
    main(["--rows", "500", "generate", "--epsilon", "1.0"])
    out = capsys.readouterr().out
    assert "total epsilon=1.00" in out and "fidelity" in out and "utility" in out and "privacy" in out


def test_cli_sweep(capsys):
    main(["sweep", "--seeds", "2"])
    out = capsys.readouterr().out
    assert "2 seeds" in out and "eps" in out
