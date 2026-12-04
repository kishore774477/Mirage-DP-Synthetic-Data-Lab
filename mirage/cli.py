"""Command line: python -m mirage <command>"""
from __future__ import annotations

import argparse
import sys

from .attacks import privacy_report
from .data import generate_real
from .evaluate import sweep, split_epsilon
from .fidelity import report as fidelity_report
from .generator import generate
from .utility import evaluate_classifier, train_classifier, tstr


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="mirage", description="Differentially private synthetic tabular data, attacked on its own output")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", type=int, default=2000)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("generate", help="generate synthetic data at one epsilon and report fidelity, utility and privacy")
    p.add_argument("--epsilon", type=float, default=1.0, help="total privacy budget")
    p = sub.add_parser("sweep", help="the privacy-utility trade-off across many epsilon values and seeds")
    p.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        real = generate_real(a.rows, seed=a.seed)
        real_test = generate_real(500, seed=a.seed + 50_000)
        e1, e2 = split_epsilon(a.epsilon)
        synth, model = generate(real, a.rows, epsilon_1way=e1, epsilon_2way=e2, seed=a.seed)
        fid = fidelity_report(real, synth)
        util = tstr(synth, real_test, seed=a.seed)
        w, b = train_classifier(real, seed=a.seed)
        baseline = evaluate_classifier(w, b, real_test)
        priv = privacy_report(real, synth)
        print(f"{a.rows} rows, total epsilon={model.epsilon_total:.2f} (1-way {model.epsilon_1way:.3f}, 2-way {model.epsilon_2way_total:.3f})\n")
        print(f"fidelity   1-way mean TVD {fid['mean_one_way']:.4f}   2-way mean TVD {fid['mean_two_way']:.4f}")
        print(f"utility    train-on-synthetic-test-on-real accuracy {util['accuracy']:.1%}   (train-on-real ceiling: {baseline['accuracy']:.1%})")
        print(f"privacy    linkage match rate {priv['linkage']['match_rate']:.1%} (chance ~{priv['linkage']['chance_rate']:.1%})")
        print(f"           of {priv['singling_out']['n_unique_real']} uniquely-identifying real rows, {priv['singling_out']['exposed_rate']:.1%} reappear in the synthetic data")
    elif a.cmd == "sweep":
        s = sweep(n_seeds=a.seeds).to_dict()
        print(f"{s['n_seeds']} seeds; train-on-real ceiling: {s['baseline_accuracy']:.1%}\n")
        print(f"{'eps':>6}{'fid 1way':>10}{'fid 2way':>10}{'utility':>10}{'singled out':>13}{'linkage':>10}")
        for p in s["points"]:
            print(f"{p['epsilon_total']:>6.2f}{p['fidelity_1way']['mean']:>10.4f}{p['fidelity_2way']['mean']:>10.4f}"
                  f"{p['utility_accuracy']['mean']:>10.1%}{p['singling_out']['mean']:>13.1%}{p['linkage_match']['mean']:>10.1%}")


if __name__ == "__main__":
    main()
