import numpy as np
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart, default_params
from control import BangBangController, rollout, make_perturbation_grid
from train import cem_train, make_training_batch, FeaturePolicy, featurize

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT_DIR, exist_ok=True)

HUMAN_DWELL = 0.2       # s -- fixed human reaction time / minimum interval between direction changes
MACHINE_DWELL = 0.01    # s -- "machine speed" comparison controller (100 Hz decision rate)
N_LIST = [1, 2, 3, 4, 5]

# Fixed *total* pole length & mass, divided into n equal rigid segments. This isolates
# "more joints" as the thing that changes with n, rather than confounding it with the
# pole simply getting shorter/lighter -- i.e. we're asking "does cutting the same pole
# into more hinged pieces make it harder to balance", which is the cleanest version of
# the question the project is actually about.
TOTAL_LEN = 2.5   # m
TOTAL_MASS = 0.8  # kg
CART_MASS = 2.0   # kg


def make_env(n):
    ll = TOTAL_LEN / n
    lm = TOTAL_MASS / n
    params = default_params(n, cart_mass=CART_MASS, link_mass=lm, link_len=ll)
    return NPendCart(n, params=params, force_limit=1e6), ll, lm


def eval_grid(env, policy_fn, T=5.0, dt=0.006, n_theta=3, n_thetadot=3):
    grid = make_perturbation_grid(env, n_theta=n_theta, n_thetadot=n_thetadot,
                                   max_angle=0.15, max_rate=0.6)
    n_ok = 0
    freqs = []
    for a, b, s0 in grid:
        ctrl = policy_fn()
        res = rollout(env, ctrl, s0, dt=dt, T=T)
        if res["success"]:
            n_ok += 1
            freqs.append(res["switch_freq"])
    success_rate = n_ok / len(grid)
    mean_freq = float(np.mean(freqs)) if freqs else float("nan")
    return success_rate, mean_freq, len(freqs)


def run(n_list=None):
    n_list = n_list if n_list is not None else N_LIST
    results_path = os.path.join(OUT_DIR, "results.json")
    weights_path = os.path.join(OUT_DIR, "weights.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else []
    weights = json.load(open(weights_path)) if os.path.exists(weights_path) else {}
    done_n = {r["n"] for r in results}
    for n in n_list:
        if n in done_n:
            print(f"[n={n}] already done, skipping")
            continue
        t_start = time.time()
        env, ll, lm = make_env(n)
        K, A, B = env.lqr()
        omega = env.fastest_unstable_freq()
        theoretical_timescale = 1.0 / omega if omega > 0 else float("inf")

        # ---- machine-speed baseline: sign(-K.s), redecided every MACHINE_DWELL, force
        #      magnitude scanned to give it the best fair shot ----
        best_machine = (0.0, float("nan"))
        for Fmag in [3, 8, 18, 35]:
            def machine_ctrl_factory(K=K, Fmag=Fmag):
                return BangBangController(-K, dwell=MACHINE_DWELL, F_mag=Fmag)
            sr, fr, _ = eval_grid(env, machine_ctrl_factory)
            if sr > best_machine[0]:
                best_machine = (sr, fr)
        machine_success, machine_freq = best_machine

        # ---- human-constrained: train weights + force magnitude via CEM, WARM-STARTED
        #      from the LQR sign-rule (a physically sensible starting heuristic) so the
        #      limited CEM budget only has to fine-tune it for the dwell constraint,
        #      not rediscover "push toward where it's falling" from scratch ----
        batch = make_training_batch(env, n_init=4, seed=42 + n, max_angle=0.15, max_rate=0.6)
        dim_q = env.dim_q
        init_fmag = 8.0
        frac0 = (init_fmag - 1.0) / (45.0 - 1.0)
        logit0 = np.log(frac0 / (1 - frac0))
        init_w = np.concatenate([-K, np.zeros(2 * dim_q), [logit0]])
        dim = 2 * (2 * dim_q) + 1
        pop = min(32, max(20, 3 * dim))
        w, fmag_trained, score = cem_train(env, dwell=HUMAN_DWELL, n_iter=10, pop=pop,
                                            batch=batch, seed=7 + n, sigma0=0.8,
                                            init_w=init_w, verbose=False)
        weights[n] = {"w": w.tolist(), "F_mag": float(fmag_trained)}

        def human_ctrl_factory(w=w, fmag=fmag_trained, env=env):
            return FeaturePolicy(w, HUMAN_DWELL, fmag, env)

        human_success, human_freq, n_succ = eval_grid(env, human_ctrl_factory)

        elapsed = time.time() - t_start
        row = dict(n=n, link_len=ll, link_mass=lm,
                   omega_max=omega, theoretical_timescale=theoretical_timescale,
                   lqr_gain_norm=float(np.linalg.norm(K)),
                   machine_success_rate=machine_success, machine_switch_freq=machine_freq,
                   human_success_rate=human_success, human_switch_freq=human_freq,
                   human_F_mag=float(fmag_trained),
                   n_grid_success=n_succ, cem_score=float(score), wall_time_s=elapsed)
        results.append(row)
        print(f"[n={n}] link_len={ll:.2f}m theory_tau={theoretical_timescale:.3f}s  "
              f"machine(0.01s): success={machine_success:.2f} freq={machine_freq:.1f}Hz  |  "
              f"human(0.2s): success={human_success:.2f} freq={human_freq:.2f}Hz  "
              f"({elapsed:.1f}s)")

        # save after every n so partial progress survives / can be resumed across calls
        with open(results_path, "w") as f:
            json.dump(sorted(results, key=lambda r: r["n"]), f, indent=2)
        with open(weights_path, "w") as f:
            json.dump(weights, f, indent=2)
    return results


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1:
        run(n_list=[int(x) for x in _sys.argv[1:]])
    else:
        run()
