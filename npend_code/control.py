import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart


class BangBangController:
    """
    Direction-only ('left' or 'right') controller.
    The *decision* (which way to push, force magnitude fixed at F_mag) is only allowed
    to change every `dwell` seconds -- this is the human-reaction-time constraint.
    dwell = 0 means "decide every simulation timestep" i.e. unconstrained/machine-speed.

    The decision rule itself is a linear readout of the state: sign(w . state).
    w can be handed in from an LQR gain (a reasonable, physically-grounded heuristic)
    or learned via the CEM optimizer in train.py (a genuinely RL-derived heuristic).
    """

    def __init__(self, w, dwell=0.2, F_mag=15.0):
        self.w = np.asarray(w, dtype=float)
        self.dwell = dwell
        self.F_mag = F_mag
        self.reset()

    def reset(self):
        self._t_last_decision = -1e9
        self._current_F = 0.0

    def act(self, t, s):
        if self.dwell <= 0 or (t - self._t_last_decision) >= self.dwell:
            raw = float(self.w @ s)
            self._current_F = self.F_mag if raw > 0 else -self.F_mag
            self._t_last_decision = t
        return self._current_F


def rollout(env: NPendCart, controller, s0, dt=0.002, T=12.0, angle_fail=1.0, track_limit=3.0):
    """
    Simulate closed loop. Returns dict with success flag, switch count/frequency,
    and the trajectory (downsampled) for plotting.
    """
    controller.reset()
    n_steps = int(T / dt)
    s = s0.copy()
    switches = 0
    last_F = None
    t = 0.0
    traj = [s.copy()]
    times = [0.0]
    failed = False
    for k in range(n_steps):
        F = controller.act(t, s)
        if last_F is not None and np.sign(F) != np.sign(last_F) and abs(F) > 1e-9 and abs(last_F) > 1e-9:
            switches += 1
        last_F = F
        s = env.step(s, F, dt)
        t += dt
        # failure conditions: any link angle too large, or cart runs off the track
        if np.any(np.abs(s[1:env.dim_q]) > angle_fail) or abs(s[0]) > track_limit or not np.all(np.isfinite(s)):
            failed = True
            break
        if k % 25 == 0:
            traj.append(s.copy())
            times.append(t)

    # "balanced" = survived the full horizon without falling over or running off the
    # track. We do NOT require the state to settle to a fixed point: relay/bang-bang
    # control of an unstable system physically produces a bounded limit-cycle-like
    # wobble around the equilibrium rather than true convergence (the same is true of
    # a human finger balancing a stick -- it never goes perfectly still). "Balanced"
    # here means "kept bounded", matching that physical reality.
    end_ok = not failed
    freq = switches / t if t > 0 else 0.0
    return {
        "success": bool(end_ok),
        "t_survived": t,
        "switches": switches,
        "switch_freq": freq,
        "traj": np.array(traj),
        "times": np.array(times),
    }


def make_perturbation_grid(env: NPendCart, n_theta=5, n_thetadot=5, max_angle=0.35, max_rate=1.5, seed=0):
    """
    Build a grid of initial conditions in a reduced 'worst link' phase-space slice:
    perturb ALL angles proportionally by a scale factor a in [-max_angle,max_angle],
    and all angular rates proportionally by b in [-max_rate,max_rate]. Cart starts at rest at 0.
    This gives a 2D (a,b) phase-space slice we can visualize/summarize per n, analogous to the
    classic single-pendulum phase portrait, while still perturbing every link.
    """
    rng = np.random.default_rng(seed)
    dim_q = env.dim_q
    n = env.n
    # random per-link direction pattern, fixed across the grid so grid points are comparable
    dirs = rng.choice([-1.0, 1.0], size=n)
    grid = []
    for a in np.linspace(-max_angle, max_angle, n_theta):
        for b in np.linspace(-max_rate, max_rate, n_thetadot):
            s0 = np.zeros(2 * dim_q)
            s0[1:dim_q] = a * dirs
            s0[dim_q + 1 :] = b * dirs
            grid.append((a, b, s0))
    return grid
