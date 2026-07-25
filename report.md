# n-link pendulum-on-a-cart: how fast do you need to react to balance it?

## What this is
A general-n cart-pole model (derived symbolically, not hand-coded per n), a machine-speed
LQR/RL baseline, and a "human-limited" bang-bang controller that can only pick a new
push direction every 0.2s (the measured human intermittent-correction rate). The question:
**as you add joints to a balanced pole, how much faster do you have to react, and at what n
does that requirement leave human reflexes behind?**

Setup: a single 2.5m / 0.8kg pole, cut into `n` equal rigid, freely-hinged segments on a
2kg cart. Fixing total length and mass means `n` is the only thing changing — this isolates
"more joints" from "shorter/lighter pole," which would confound the result.

## Method (each piece, briefly)
1. **`derive_dynamics.py`** — Lagrangian mechanics for an arbitrary n-link chain, done
   symbolically with sympy so the equations of motion are generated on demand for any n,
   not re-derived by hand. Cached per n (n=5 takes ~1 min to derive once).
2. **`simulate.py`** — RK4 simulator, numerical linearization about the upright
   equilibrium, and an LQR baseline used as the "ideal/unconstrained" reference controller
   and to compute a quick theoretical proxy for the reaction-time budget (`1/ω_max`, the
   timescale of the fastest unstable mode).
3. **`control.py`** — bang-bang ("push left" / "push right", fixed force magnitude)
   controller with a **dwell time**: the control decision can only change every `dwell`
   seconds. `dwell → 0` is a machine-speed controller; `dwell = 0.2s` is the human case.
   "Balanced" is defined as *bounded*, not *converged to a fixed point* — a relay-controlled
   unstable system (or a finger balancing a stick) never goes perfectly still, it settles
   into a bounded wobble, so that's the right success criterion here.
4. **`train.py`** — a cross-entropy-method (CEM) evolutionary optimizer that learns both the
   linear switching rule (a function of the current state *and* a half-dwell-ahead predicted
   state — a crude stand-in for the predictor-feedback models used in the human
   stick-balancing literature) and the force magnitude, for each n, under the dwell
   constraint. This is the "RL" side of the project — nothing here is hand-tuned.
5. **`experiment.py`** / **`critical_dwell.py`** — sweeps over n and over dwell time,
   recording success rate (fraction of a phase-space grid of initial tilts/rates that stays
   bounded) and mean switching frequency.

## Headline results

**Figure 1 — critical reaction time vs n.** For each n, the fastest dwell time at which the
policy still stabilizes at least half the test grid:

| n | empirical critical reaction time | naive theory proxy (1/ω_max) |
|---|---|---|
| 1 | **0.198 s** | 0.365 s |
| 2 | 0.043 s | 0.151 s |
| 3 | 0.016 s | 0.088 s |
| 4 | 0.001 s | 0.060 s |
| 5 | 0.0005 s | 0.044 s |

n=1 lands almost exactly on the ~0.2s human reaction-time limit — which matches reality:
people really can balance a single long pole on a cart/hand. By n=2 the required reaction
time is an order of magnitude faster than any human can manage; by n=4–5 it's in the
millisecond range, squarely in "needs a digital controller" territory. The theory proxy
(from the plain undelayed linearization) is directionally right but overestimates the true
margin by ~2–4x, because it ignores that a held, sampled bang-bang decision loses
information for the whole dwell window, not just at one instant — worth knowing if you
extend this with a rigorous delay-margin calculation (Insperger/Stépán-style) instead of
the cheap proxy used here.

**Figure 2 — switching frequency vs n.** Even letting each policy run at *its own*
best-achievable speed, the number of direction reversals per second needed to stay balanced
grows roughly geometrically with n (machine controller climbs from ~60Hz toward its
ceiling; the human-limited controller's *achievable* frequency collapses because it simply
can't be fast enough past n≈3).

**Figure 3 — feasibility at the fixed human 0.2s reaction time.** The most direct answer:
basin-of-attraction size (fraction of tested initial tilts/rates that can be recovered)
drops from ~55% at n=1 to **0% by n=2**, for both the machine and human-limited controller
under that specific timing constraint — though the machine controller keeps recovering
partial feasibility at higher n if it's allowed to react faster (see Fig. 1/2), which the
human controller never gets to do.

**Figure 4 — LQR gain norm vs n.** The optimal continuous-control feedback gain grows
by roughly an order of magnitude per added link (133 → 50,000+ from n=1 to n=5) — a rough
proxy for how "twitchy" and sensitive to noise the ideal controller has to become, which is
a second, independent reason (beyond pure reaction time) that this gets hard fast.

## What the learned heuristic looks like
Inspecting the CEM-learned decision weights (`weights.json`) across n, a consistent
structural pattern shows up: the **base link's angle** carries by far the largest weight,
with each successively higher link contributing a smaller correction that **alternates in
sign** up the chain (link 1 positive, link 2 negative, link 3 positive, …). In plain terms,
the learned rule is roughly: *primarily watch how the segment nearest the cart is leaning
and push to correct that; treat the tilt of each link further out as a smaller, alternating
refinement on top of that primary correction* — rather than, say, "watch the very top of the
pole," which is the intuition most people reach for first (and which turns out not to be
what an optimized policy actually leans on).

## Honest limitations / where this is a first pass, not a finished study
- This studies **regulation/balance** (recovering from small tilts near upright), not full
  **swing-up** from hanging down — a substantially harder, separate control problem.
- The "critical reaction time" is found via a coarse dwell grid + CEM with a fairly small
  compute budget (for a full project you'd want a larger population/more iterations,
  especially for n≥3 where the search space is large and CEM may be leaving performance on
  the table — several "0% success" results at high n are plausibly "CEM didn't find it,"
  not proof that *no* linear policy exists).
- The bang-bang force magnitude is fixed per-n (learned once, not adaptive within a
  trajectory) — real human control is more graded than pure two-level bang-bang.
- The theoretical delay-margin proxy is a cheap stand-in, not a rigorous
  sampled-data/time-delay stability analysis.

## Files
- `npend_code.zip` — full source (`derive_dynamics.py`, `simulate.py`, `control.py`,
  `train.py`, `experiment.py`, `critical_dwell.py`, `make_plots.py`)
- `results.json`, `critical_dwell.json`, `weights.json` — raw data behind every figure
- `fig1`–`fig4` — the plots above
