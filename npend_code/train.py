import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart
from control import BangBangController, rollout


def featurize(s, env, dwell):
    """
    Feature vector for the decision rule. In addition to the raw state we add a
    crude 'predictor' feature (state extrapolated half a dwell-period forward using
    current velocities) -- this mirrors the delay-compensating predictor-feedback
    models used in the human stick-balancing literature, and is what lets a
    hold-and-wait controller anticipate rather than always react a beat late.
    """
    dim_q = env.dim_q
    pred = s.copy()
    pred[:dim_q] += s[dim_q:] * (dwell / 2.0)
    return np.concatenate([s, pred])


class FeaturePolicy:
    def __init__(self, w, dwell, F_mag, env):
        self.w = w
        self.dwell = dwell
        self.F_mag = F_mag
        self.env = env
        self.reset()

    def reset(self):
        self._t_last = -1e9
        self._F = 0.0

    def act(self, t, s):
        if self.dwell <= 0 or (t - self._t_last) >= self.dwell:
            feat = featurize(s, self.env, self.dwell)
            raw = float(self.w @ feat)
            self._F = self.F_mag if raw > 0 else -self.F_mag
            self._t_last = t
        return self._F


def make_training_batch(env, n_init=10, max_angle=0.25, max_rate=1.0, seed=1):
    rng = np.random.default_rng(seed)
    dim_q = env.dim_q
    n = env.n
    batch = []
    for _ in range(n_init):
        dirs = rng.choice([-1.0, 1.0], size=n)
        a = rng.uniform(0.05, max_angle)
        b = rng.uniform(-max_rate, max_rate)
        s0 = np.zeros(2 * dim_q)
        s0[1:dim_q] = a * dirs
        s0[dim_q + 1:] = b * dirs
        batch.append(s0)
    return batch


def evaluate_policy(env, genome, dwell, batch, T=6.0, dt=0.004, fmag_bounds=(1.0, 45.0)):
    w = genome[:-1]
    # last gene controls force magnitude, mapped through a sigmoid into fmag_bounds
    frac = 1.0 / (1.0 + np.exp(-genome[-1]))
    F_mag = fmag_bounds[0] + frac * (fmag_bounds[1] - fmag_bounds[0])
    total = 0.0
    n_ok = 0
    for s0 in batch:
        pol = FeaturePolicy(w, dwell, F_mag, env)
        res = rollout(env, pol, s0, dt=dt, T=T)
        # reward: survive time + big bonus for full success - penalize switching a little
        r = res["t_survived"] - 0.05 * res["switches"] / max(res["t_survived"], 1e-3)
        if res["success"]:
            r += 20.0
            n_ok += 1
        total += r
    return total / len(batch), n_ok / len(batch), F_mag


def cem_train(env, dwell, F_mag=None, n_iter=25, pop=48, elite_frac=0.2, seed=0, batch=None,
              init_w=None, sigma0=1.0, verbose=True):
    """
    Optimizes both the linear switching-rule weights AND the (fixed, bang-bang) force
    magnitude jointly via CEM. Returns (w, F_mag, score).
    """
    rng = np.random.default_rng(seed)
    dim = 2 * (2 * env.dim_q) + 1  # state+predicted-state features, plus 1 force-magnitude gene
    mean = np.zeros(dim) if init_w is None else init_w.copy()
    sigma = np.ones(dim) * sigma0
    n_elite = max(2, int(pop * elite_frac))
    if batch is None:
        batch = make_training_batch(env, n_init=10, seed=seed + 100)

    best_genome, best_score, best_fmag = mean.copy(), -1e18, F_mag or 10.0
    for it in range(n_iter):
        pop_g = mean[None, :] + sigma[None, :] * rng.standard_normal((pop, dim))
        scores = np.zeros(pop)
        succs = np.zeros(pop)
        fmags = np.zeros(pop)
        for i in range(pop):
            scores[i], succs[i], fmags[i] = evaluate_policy(env, pop_g[i], dwell, batch)
        elite_idx = np.argsort(scores)[-n_elite:]
        elite = pop_g[elite_idx]
        mean = elite.mean(axis=0)
        sigma = elite.std(axis=0) + 1e-3
        if scores[elite_idx[-1]] > best_score:
            best_score = scores[elite_idx[-1]]
            best_genome = pop_g[elite_idx[-1]].copy()
            best_fmag = fmags[elite_idx[-1]]
        if verbose:
            print(f"  n={env.n} dwell={dwell:.2f} iter {it:02d}  best_score={best_score:.2f} "
                  f"mean_success={succs.mean():.2f} Fmag~{best_fmag:.1f}")
    return best_genome[:-1], best_fmag, best_score


if __name__ == "__main__":
    env = NPendCart(1)
    batch = make_training_batch(env, n_init=8, seed=1)
    w, fmag, score = cem_train(env, dwell=0.2, n_iter=15, pop=40, batch=batch)
    print("final w", w, "F_mag", fmag, "score", score)
