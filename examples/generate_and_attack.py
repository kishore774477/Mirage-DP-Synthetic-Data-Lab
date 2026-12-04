"""Generate a DP synthetic release at a chosen epsilon, then attack it on the spot.

    python examples/generate_and_attack.py                 # epsilon=1.0
    python examples/generate_and_attack.py --epsilon 0.1    # tighter budget, more noise
    python examples/generate_and_attack.py --epsilon 30     # loose budget, closer to the real data
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mirage import fidelity_report, generate, generate_real, privacy_report, tstr    # noqa: E402
from mirage.evaluate import split_epsilon                                            # noqa: E402
from mirage.utility import evaluate_classifier, train_classifier                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epsilon", type=float, default=1.0, help="total privacy budget to spend")
ap.add_argument("--rows", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

real = generate_real(a.rows, seed=a.seed)
real_test = generate_real(500, seed=a.seed + 50_000)
e1, e2 = split_epsilon(a.epsilon)
synth, model = generate(real, a.rows, epsilon_1way=e1, epsilon_2way=e2, seed=a.seed)

w, b = train_classifier(real, seed=a.seed)
ceiling = evaluate_classifier(w, b, real_test)["accuracy"]
util = tstr(synth, real_test, seed=a.seed)
fid = fidelity_report(real, synth)
priv = privacy_report(real, synth)

print(f"{a.rows} real rows, epsilon spent: {model.epsilon_total:.3f} "
      f"(1-way {model.epsilon_1way:.3f}, 2-way {model.epsilon_2way_total:.3f} across {len(model.edges)} chain edges)\n")
print("fidelity (total variation distance, 0 = identical, lower is better)")
print(f"  mean 1-way: {fid['mean_one_way']:.4f}   mean 2-way: {fid['mean_two_way']:.4f}")
print(f"  worst single column: {max(fid['one_way_tvd'], key=fid['one_way_tvd'].get)} ({max(fid['one_way_tvd'].values()):.4f})\n")
print("utility (train on synthetic, test on real)")
print(f"  TSTR accuracy: {util['accuracy']:.1%}   TRTR ceiling: {ceiling:.1%}   gap: {max(0, ceiling - util['accuracy']):.1%}\n")
print("privacy attacks against this release's own output")
lk, so = priv["linkage"], priv["singling_out"]
print(f"  linkage:      {lk['match_rate']:.1%} of real rows exact-match a synthetic row (chance floor {lk['chance_rate']:.1%})")
print(f"  singling out: {so['exposed_rate']:.1%} of the {so['n_unique_real']} uniquely-identifying real rows reappear in the synthetic table")
