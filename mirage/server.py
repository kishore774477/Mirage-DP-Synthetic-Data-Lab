"""FastAPI app: generate, attack, and score DP synthetic data; the dashboard."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .attacks import privacy_report
from .data import COLUMNS, generate_real
from .evaluate import EPSILON_PRESETS, split_epsilon, sweep
from .fidelity import report as fidelity_report
from .generator import generate
from .utility import evaluate_classifier, train_classifier, tstr

ROOT = Path(__file__).resolve().parent.parent
N_ROWS, N_TEST = 2000, 500


class GenerateReq(BaseModel):
    epsilon: float = 1.0
    seed: int = 1


def create_app(precompute: bool = True) -> FastAPI:
    state: dict = {"sweep": None, "computing": False}

    def build(seed: int) -> None:
        real = generate_real(N_ROWS, seed=seed)
        real_test = generate_real(N_TEST, seed=seed + 50_000)
        w, b = train_classifier(real, seed=seed)
        baseline = evaluate_classifier(w, b, real_test)
        state.update(seed=seed, real=real, real_test=real_test, baseline=baseline, synth=None, model=None, result=None)

    def run_generate(epsilon: float, seed: int) -> dict:
        e1, e2 = split_epsilon(epsilon)
        synth, model = generate(state["real"], N_ROWS, epsilon_1way=e1, epsilon_2way=e2, seed=seed)
        fid = fidelity_report(state["real"], synth)
        util = tstr(synth, state["real_test"], seed=seed)
        priv = privacy_report(state["real"], synth)
        state["synth"], state["model"] = synth, model
        state["result"] = {"epsilon_requested": epsilon, "epsilon_total": round(model.epsilon_total, 4), "fidelity": fid, "utility": util,
                            "privacy": priv, "baseline_accuracy": state["baseline"]["accuracy"]}
        return state["result"]

    build(int(os.getenv("MIRAGE_SEED", "1")))
    run_generate(1.0, state["seed"])

    if precompute:
        def work():
            state["computing"] = True
            try:
                state["sweep"] = sweep(n_seeds=6).to_dict()
            finally:
                state["computing"] = False
        threading.Thread(target=work, daemon=True).start()

    app = FastAPI(title="Mirage", version=__version__, description="Differentially private synthetic tabular data, attacked on its own output.")
    app.state.get = lambda: state

    @app.get("/api/meta")
    def meta():
        return {"version": __version__, "columns": list(COLUMNS), "n_rows": N_ROWS, "n_test": N_TEST, "seed": state["seed"],
                "baseline_accuracy": state["baseline"]["accuracy"], "epsilon_presets": list(EPSILON_PRESETS), "sweeps_ready": state["sweep"] is not None}

    @app.get("/api/result")
    def result():
        if state["result"] is None:
            raise HTTPException(409, "nothing generated yet")
        return state["result"]

    @app.get("/api/sample")
    def sample(which: str = "synth", limit: int = 20):
        table = state["synth"] if which == "synth" else state["real"] if which == "real" else None
        if table is None:
            raise HTTPException(400, "which must be 'real' or 'synth' (and synth needs a generate first)")
        return table.to_rows(limit=min(limit, 100))

    @app.post("/api/generate")
    def generate_(req: GenerateReq):
        if not 0.01 <= req.epsilon <= 1000:
            raise HTTPException(400, "epsilon must be between 0.01 and 1000")
        return run_generate(req.epsilon, req.seed)

    @app.post("/api/reset")
    def reset(seed: int = 1):
        build(seed)
        run_generate(1.0, seed)
        return {"seed": seed}

    @app.get("/api/sweep")
    def sweep_():
        return {"sweep": state["sweep"], "computing": state["computing"]}

    @app.post("/api/sweep")
    def sweep_run(n_seeds: int = 6):
        if not 2 <= n_seeds <= 30:
            raise HTTPException(400, "n_seeds must be between 2 and 30")
        state["sweep"] = sweep(n_seeds=n_seeds).to_dict()
        return state["sweep"]

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app
