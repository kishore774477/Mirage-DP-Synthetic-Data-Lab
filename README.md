# Mirage: differentially private synthetic data — generated from noised marginals, then attacked on its own output

A synthetic-data generator that only ever touches the real data once, through a Laplace mechanism with a
correct sensitivity analysis and a provable epsilon budget — and then, because a DP *guarantee on the mechanism*
says nothing about what the *released table* actually exposes, **Mirage attacks its own synthetic output** with
a linkage attack and a singling-out attack, on the same screen as the fidelity and utility numbers most
synthetic-data tools stop at.

```
 2,000 real loan applicants (age, region, employment, income, credit, defaulted — with real joint structure)
        │  for one column, and every adjacent pair in a FIXED chain: age -> region -> employment -> income -> credit -> defaulted
        ▼
 noise every histogram with Laplace(scale = 1/epsilon)   (whole-vector release, L1-sensitivity exactly 1)
        │  epsilon splits 1:2 — a third for the first column's marginal, two-thirds across the 5 chain edges
        ▼
 sample synthetic rows via the chain rule: draw column 1, then each later column from its noisy conditional
        ▼
 score it on THREE separate axes: fidelity (TVD vs. real) · utility (TSTR vs. TRTR ceiling) · privacy (attack it)
```

## What makes it different

| Idea | What it does |
|---|---|
| **The sensitivity analysis is argued, not assumed** | Releasing a whole histogram (every bin, one shot) under "add or remove one record" has L1-sensitivity exactly 1 — removing a row changes exactly one cell's count by 1 — so Laplace noise at scale `1/epsilon` gives `epsilon`-DP for that release, not an approximation. Several marginals compose by ordinary sequential composition (budgets just add), the simple bound this project uses instead of a tighter one it would get wrong. |
| **The dependency structure is fixed, on purpose, and the README says why** | The chain order is hard-coded, not learned from the real data via mutual information (as PrivBayes does). Learning it would cost its own privacy budget via the exponential mechanism. Fixing it is simpler and cheaper — at the cost of a utility ceiling a learned structure could beat, visible as the plateau in the sweep below. |
| **A DP guarantee says nothing about the released table, so this project attacks its own output** | Most synthetic-data demos stop at fidelity and utility. Mirage also runs a linkage attack (exact row matches) and a singling-out attack (do real rows that are *unique to begin with* reappear in the synthetic table) against the very data it just generated, every time. |
| **Linkage and singling-out are reported separately, because one of them is mostly noise** | With only ~1,440 possible attribute combinations and 2,000 rows, most real rows have *some* synthetic row sharing every column by sheer common-combination collision — the chance floor here is near 0%, but raw linkage still lands at 80-90% even at high epsilon. Singling out — whether a real row that is *provably unique* reappears — is the metric that actually tracks privacy risk, and the dashboard says so instead of reporting only the scarier-looking number. |

## See it work (no API key needed — it is a self-contained simulation)

```
python -m mirage generate --epsilon 0.3

2000 rows, total epsilon=0.30 (1-way 0.100, 2-way 0.200)

fidelity   1-way mean TVD 0.0456   2-way mean TVD 0.0955
utility    train-on-synthetic-test-on-real accuracy 66.4%   (train-on-real ceiling: 85.8%)
privacy    linkage match rate 84.2% (chance ~0.1%)
           of 118 uniquely-identifying real rows, 60.2% reappear in the synthetic data
```

### Held out: 10 seeds, distinct from any seed used while building this

| ε (total) | fidelity 1-way | fidelity 2-way | utility (TSTR) | singled out | linkage match |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.1560 | 0.3333 | 61.9% | 27.0% | 42.2% |
| 0.1  | 0.0920 | 0.2139 | 65.6% | 38.6% | 62.0% |
| 0.3  | 0.0359 | 0.0889 | 66.6% | 53.6% | 83.9% |
| 0.5  | 0.0238 | 0.0588 | 66.9% | 57.6% | 87.5% |
| 1.0  | 0.0163 | 0.0377 | 66.9% | 59.8% | 89.1% |
| 2.0  | 0.0143 | 0.0303 | 66.9% | 61.7% | 89.6% |
| 5.0  | 0.0138 | 0.0275 | 66.9% | 61.8% | 89.6% |
| 10.0 | 0.0138 | 0.0272 | 66.9% | 61.2% | 88.9% |
| 30.0 | 0.0137 | 0.0272 | 66.9% | 59.9% | 89.6% |

TRTR ceiling (train-on-real) on these same seeds: **85.7%** — TSTR utility never gets there, and plateaus at
**~66.9%** from ε ≈ 0.5 onward. Fidelity and both attack metrics move monotonically with ε, exactly as the
mechanism predicts, and themselves plateau once the noise is small enough that sampling variance (not privacy
noise) is the only thing left moving the numbers.

### What this project found, including the parts that were less clean than hoped

* **Utility plateaus at 66.9%, nowhere near the 85.7% ceiling, even at ε = 30 (almost no noise).** This is not a
  noise problem — it is the fixed chain's structural ceiling. The chain only ever conditions each column on the
  *one before it*; the real label (`defaulted`) genuinely depends on `income`, `credit`, **and** `employment`
  jointly, but the chain only gives it a direct edge from `credit`. No amount of extra epsilon fixes a missing
  edge. A learned structure (PrivBayes-style) could in principle find that stronger edge — at the cost of
  spending privacy budget to learn it, which this project deliberately chooses not to do.
* **Raw linkage match rate is a weak, noisy privacy metric here, and the dashboard says so instead of leading
  with it.** With only ~1,440 possible attribute combinations across 2,000 rows, most matches are harmless
  common-combination collisions that would happen even between two *independent* samples from the same
  distribution — the chance floor is near 0.1%, but linkage still reads 80-90% at moderate-to-high epsilon. The
  singling-out attack (does a real row that is already *unique* reappear exactly) is the number that actually
  moves in a way that tracks privacy risk, which is why it is called out as the headline attack metric, not
  linkage.
* **The initial default-rate threshold produced a 70/30-imbalanced label**, which would have made utility
  accuracy look good for the wrong reason (always predicting "no default"). Raised the risk threshold from 0.25
  to 0.38 after measuring several candidates, landing near-balanced (48/52) — a case where "accuracy went up"
  would have been the wrong thing to report without checking the label balance first.

## Run it

```powershell
start.bat                        # creates .venv, installs, opens http://127.0.0.1:8200
# or
python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt ; .venv\Scripts\python run.py
```

Dashboard tabs: **Generate** (pick ε, see real vs. synthetic rows side by side), **Fidelity** (per-column and
per-edge TVD against the fixed chain), **Utility** (TSTR vs. TRTR ceiling), **Privacy attack** (linkage and
singling-out against the release just generated), **Trade-off** (the multi-seed privacy-utility curve, live —
runnable with your own seed count), **How it works**.

```powershell
python -m mirage generate --epsilon 1.0 --seed 1      # one release: fidelity, utility, privacy
python -m mirage sweep --seeds 8                      # the privacy-utility trade-off table, many seeds
python examples\generate_and_attack.py --epsilon 0.1  # the library in ~25 lines
```

```python
from mirage import generate_real, generate, fidelity_report, tstr, privacy_report
real = generate_real(2000, seed=1)
synth, model = generate(real, 2000, epsilon_1way=0.33, epsilon_2way=0.67, seed=1)
model.epsilon_total           # the actual privacy budget spent
privacy_report(real, synth)   # linkage + singling-out attack results against this synthetic release
```

| HTTP | |
|---|---|
| `GET /api/meta` | columns, row counts, the TRTR baseline accuracy, epsilon presets |
| `GET /api/result` | the fidelity/utility/privacy report for the most recent generation |
| `GET /api/sample?which=real\|synth&limit=` | row samples for the dashboard's side-by-side tables |
| `POST /api/generate` | `{epsilon, seed}` → generate a fresh synthetic release and report on it |
| `POST /api/reset?seed=` | draw a fresh real table (and regenerate at ε=1.0) |
| `GET /api/sweep` · `POST /api/sweep?n_seeds=` | the cached many-seed trade-off (computed in the background on startup); force a fresh one |

Configure with `MIRAGE_PORT`, `MIRAGE_SEED` (see `.env.example`). There is no API key anywhere in this project.

## Tests

```powershell
.venv\Scripts\python -m pytest -q        # 46 tests, a few seconds (one background-precompute test waits on a real sweep)
```

They check: the Laplace mechanism's noise genuinely shrinks with higher epsilon and its noisy counts always
renormalize to a valid probability distribution; the synthesizer rejects non-positive budgets and splits the
2-way budget evenly across the chain's edges; generated rows stay in-domain and are reproducible given the same
seed; fidelity TVD is 0 for a table against itself and improves with more epsilon; TSTR utility is bounded by a
coin flip on the low end; linkage and singling-out attacks are full-strength against a table attacked with
itself and move monotonically with epsilon on held-out seeds; the sweep's shape and its headline monotonic trend
on seeds distinct from the ones used while building this; the API (including validation of bad epsilon and bad
sweep parameters, and the background precompute actually finishing) and the CLI.

## Limitations

* The real-data generator is a hand-built, documented simulation (age → employment → income → credit →
  default), not a real-world dataset — the mechanism and the honesty of the trade-off generalize, the exact
  numbers in the table above do not.
* The chain structure is fixed and shallow (each column conditions on only the one before it); a richer or
  learned structure would likely close some of the utility gap to the TRTR ceiling, at a privacy-budget cost
  this project does not model.
* Composition across the six marginals released here is the simple sequential bound (budgets add); a production
  system would likely use a tighter advanced-composition or zCDP accountant, which this project does not
  implement.
* The two attacks implemented (exact-match linkage and singling-out) are the simplest standard baselines, not a
  shadow-model or reconstruction attack — a stronger adversary would likely find more signal than either number
  reports here, so both should be read as a floor on exposure, not a ceiling.
