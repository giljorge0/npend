# n-link pendulum-on-a-cart: reaction time, RL, and the limits of human balance

How fast do you have to react to keep an inverted pendulum balanced on a cart — and how
does that requirement scale as you go from a simple pendulum to a double, triple, or
n-link chain? This project builds a general-n cart-pole simulator, trains controllers
under a human-plausible reaction-time constraint, and measures where human reflexes
stop being fast enough.

**Headline result:** for a fixed 2.5m/0.8kg pole split into `n` equal rigid segments, the
fastest reaction time needed to keep it balanced collapses from ~0.2s at n=1 (right at
the measured human reaction-time limit — and yes, people really can balance a broomstick)
to ~0.04s at n=2, ~0.016s at n=3, and sub-millisecond by n=4–5.

![critical reaction time vs n](out/fig1_critical_reaction_time_vs_n.png)

## Status

This is a first pass, not a finished study. It works end-to-end and produces real,
physically sensible results, but the RL side (CEM, see below) is running on a small
compute budget, especially for n≥3, and the project currently only covers the
**balance/regulation** problem (recovering from small tilts near upright) — not full
**swing-up** from hanging down. See [Limitations](#limitations--good-first-issues) before
trusting any specific number too far.

## What's actually here

1. **A general n-link cart-pole model**, derived symbolically (not hand-coded per n) via
   Lagrangian mechanics, so `n` is a real parameter of the codebase.
2. **An LQR baseline** and a numerical linearization used to compute an analytical proxy
   for the reaction-time budget available at each n.
3. **A human-reaction-time-constrained bang-bang controller**: direction (push left/right,
   fixed force magnitude) can only change every `dwell` seconds. `dwell → 0` is a
   machine-speed controller; `dwell = 0.2s` models the ~200ms human intermittent
   correction rate reported in the motor-control literature.
4. **An evolutionary RL method (CEM)** that learns both the switching rule (a function of
   current + half-dwell-ahead predicted state) and the force magnitude, per n, under the
   dwell constraint — nothing here is hand-tuned.
5. **Sweeps over n and over reaction time**, producing the plots above: critical reaction
   time vs n, switching frequency vs n, basin-of-attraction size at fixed human timing,
   and LQR gain growth (a proxy for why this gets hard).
6. **A learned heuristic**: inspecting the trained policy weights across n shows a
   consistent pattern — the base link's angle dominates the decision, with each
   successive link contributing a smaller, alternating-sign correction. Not "watch the
   tip," which is most people's first guess.

Full write-up with the actual numbers and figures: [`report.md`](report.md).

## Setup

```bash
pip install numpy scipy sympy matplotlib
```

No GPU, no other dependencies, no external data. Everything (symbolic dynamics, training
data, policies) is generated on first run.

## Usage

```bash
# Reproduce the plots from the included results/*.json
python3 make_plots.py

# Re-run the full experiment sweep from scratch (~5-10 min for n=1..5)
python3 experiment.py

# Fine-grained reaction-time sweep per n (produces the critical-reaction-time curve)
python3 critical_dwell.py            # all n
python3 critical_dwell.py 1 2 3      # just these

# Sanity-check the dynamics/LQR baseline for n=1..3
python3 simulate.py
```

Both `experiment.py` and `critical_dwell.py` checkpoint to `out/*.json` after every `n`
and skip work that's already done, so they're safe to interrupt and resume.

## Project structure

```
derive_dynamics.py   # symbolic Lagrangian derivation of the n-link EOM, cached per n
simulate.py           # RK4 simulator, linearization, LQR baseline
control.py            # bang-bang controller with dwell-time hold, rollout + metrics
train.py              # CEM optimizer (the "RL" — learns switching rule + force magnitude)
experiment.py         # main sweep: machine vs human-constrained controllers, across n
critical_dwell.py     # fine reaction-time grid per n -> critical reaction time curve
make_plots.py         # turns out/*.json into the figures above

cache/                # (auto-created) pickled symbolic dynamics per n
out/                  # (auto-created) results.json, weights.json, critical_dwell.json, figures
```

## Key parameters

| Where | What |
|---|---|
| `experiment.py` | `TOTAL_LEN`, `TOTAL_MASS`, `CART_MASS` — physical pole/cart dimensions |
| `experiment.py` | `HUMAN_DWELL` (0.2s), `MACHINE_DWELL` (0.01s) — reaction-time constraints |
| `critical_dwell.py` | `DWELLS_BY_N` — which reaction times get scanned per n |
| `train.py` | `cem_train()` args — population size, iterations, initial noise (`sigma0`) |

## Limitations / good first issues

- **Regulation only, no swing-up.** Extending `rollout()`'s success criterion and initial
  conditions to reward swinging up from hanging-down is a substantial, separate control
  problem and the natural next milestone.
- **CEM is underpowered at higher n.** Several "0% success" results at n≥4 are plausibly
  "the optimizer didn't find a working policy" rather than "no linear policy exists."
  Swapping `train.py`'s CEM for a real RL algorithm (PPO/SAC via Stable-Baselines3) using
  the same `FeaturePolicy` interface is the highest-leverage improvement.
- **Fixed bang-bang force magnitude.** Real human correction is graded, not strictly
  two-level. Worth trying a 3+ level or continuous-within-dwell action space.
- **Theoretical proxy is crude.** `1/ω_max` from the undelayed linearization is directionally
  right but overestimates the true feasible reaction time by 2-4x. A rigorous sampled-data
  / time-delay stability analysis (Insperger & Stépán-style) would let you check the
  empirical critical-dwell curve against theory properly instead of against a cheap stand-in.
- **Perturbation grid is coarse** (a handful of points per n, scaled proportionally across
  all links at once) rather than a true high-dimensional basin-of-attraction estimate.

## License

MIT (or pick whatever you prefer before pushing — not currently specified).
