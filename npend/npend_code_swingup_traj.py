"""
Trajectory-optimization swing-up via shooting method + CEM, generalized to any n.

Rather than hand-deriving an energy-shaping control LAW (fragile, sign-convention-prone,
and for n>=2 not even well-posed as a single feedback law -- you cannot independently
command n unactuated joints with 1 actuator), we directly optimize an OPEN-LOOP force
trajectory (a sequence of piecewise-constant segments) for a SPECIFIC given starting
state, using black-box search (CEM) against the actual nonlinear simulator. Once the
optimized trajectory brings the system within the LQR's capture window at some time t*,
we splice: play the open-loop trajectory up to t*, then hand off to LQR forever after.

This is the same practical strategy used in the published double/triple pendulum swing-up
literature (Graichen et al.): compute a feedforward/optimized trajectory offline for the
specific task, then stabilize locally with feedback. It generalizes to any n without
needing a new hand-derived control law each time.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart, default_params

TOTAL_LEN, TOTAL_MASS, CART_MASS = 2.5, 0.8, 2.0

def make_env(n):
    return NPendCart(n, params=default_params(n, cart_mass=CART_MASS, link_mass=TOTAL_MASS/n, link_len=TOTAL_LEN/n), force_limit=1e6)

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def capture_ok(env, s, capture_angle=None, capture_rate=None):
    dimQ = env.dim_q
    if capture_angle is None:
        capture_angle = 0.45 / (env.n ** 1.6)
    if capture_rate is None:
        capture_rate = 1.4 / (env.n ** 1.6)
    th = wrap(s[1:dimQ]); thd = s[dimQ+1:]
    return np.all(np.abs(th) < capture_angle) and np.all(np.abs(thd) < capture_rate)

def simulate_traj(env, s0, forces, seg_dt, substeps=6):
    dt = seg_dt/substeps
    s = s0.copy()
    t = 0.0
    capture_t = None
    for F in forces:
        for _ in range(substeps):
            s = env.step(s, F, dt)
            t += dt
            if not np.all(np.isfinite(s)):
                return s, t, capture_t, False
            if capture_t is None and capture_ok(env, s):
                capture_t = t
    return s, t, capture_t, True

def cost_of_traj(env, s0, forces, seg_dt):
    s_final, t_final, capture_t, ok = simulate_traj(env, s0, forces, seg_dt)
    if not ok:
        return 1e6, None
    dimQ = env.dim_q
    th = wrap(s_final[1:dimQ]); thd = s_final[dimQ+1:]
    c = np.sum(th**2)*4.0 + np.sum(thd**2)*1.2 + 0.02*s_final[0]**2 + 0.05*s_final[dimQ]**2
    if capture_t is not None:
        c -= 5.0  # bonus for ever having reached the capture window
        c += capture_t * 0.02  # mild preference for reaching it sooner
    return c, capture_t

def cem_optimize_trajectory(env, s0, n_segments=40, seg_dt=0.15, F_max=30.0,
                             pop=64, n_iter=40, elite_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    mean = np.zeros(n_segments)
    sigma = np.ones(n_segments) * F_max * 0.6
    n_elite = max(2, int(pop*elite_frac))
    best_forces, best_cost, best_capture = mean.copy(), 1e18, None
    for it in range(n_iter):
        pop_f = np.clip(mean[None,:] + sigma[None,:]*rng.standard_normal((pop, n_segments)), -F_max, F_max)
        costs = np.zeros(pop)
        captures = [None]*pop
        for i in range(pop):
            costs[i], captures[i] = cost_of_traj(env, s0, pop_f[i], seg_dt)
        elite_idx = np.argsort(costs)[:n_elite]
        elite = pop_f[elite_idx]
        mean = elite.mean(axis=0)
        sigma = elite.std(axis=0) + 0.5
        if costs[elite_idx[0]] < best_cost:
            best_cost = costs[elite_idx[0]]
            best_forces = pop_f[elite_idx[0]].copy()
            best_capture = captures[elite_idx[0]]
        if it % 5 == 0:
            print(f"  iter {it:03d} best_cost={best_cost:8.3f} capture_t={best_capture}")
    return best_forces, best_cost, best_capture

if __name__ == "__main__":
    import sys as _s
    n = int(_s.argv[1]) if len(_s.argv) > 1 else 1
    scenario = _s.argv[2] if len(_s.argv) > 2 else "down"
    env = make_env(n)
    dimQ = env.dim_q
    s0 = np.zeros(2*dimQ)
    if scenario == "down":
        s0[1:dimQ] = np.pi
        s0[1] += 0.02
    elif scenario == "mixed" and n >= 2:
        s0[1] = 0.05          # link 1 near up
        s0[2:dimQ] = np.pi    # rest hanging down
    print(f"n={n} scenario={scenario} s0={np.round(s0,2)}")
    seg_dt = 0.15
    forces, cost, capture_t = cem_optimize_trajectory(env, s0, n_segments=50, seg_dt=seg_dt, n_iter=50, pop=72, seed=1)
    print("best cost", cost, "capture_t", capture_t)
    out = {"n": n, "scenario": scenario, "s0": s0.tolist(), "seg_dt": seg_dt,
           "forces": forces.tolist(), "capture_t": capture_t, "cost": cost}
    out_path = os.path.join(os.path.dirname(__file__), "..", "out", f"swingup_n{n}_{scenario}.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print("saved to", out_path)
