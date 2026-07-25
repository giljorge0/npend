import numpy as np
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart, default_params
from control import BangBangController, rollout, make_perturbation_grid

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "out")
TOTAL_LEN = 2.5
TOTAL_MASS = 0.8
CART_MASS = 2.0

DWELLS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40]
FMAGS = [3, 5, 8, 12, 18, 25, 35]

# per-n dwell grids, refined around where each n's critical dwell actually falls
# (found by a first coarse pass) so we get good resolution without wasting time
# scanning ranges that are obviously all-success or all-failure.
DWELLS_BY_N = {
    1: [0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35],
    2: [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
    3: [0.002, 0.004, 0.006, 0.008, 0.01, 0.015, 0.02, 0.025, 0.03],
    4: [0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.015, 0.02],
    5: [0.0005, 0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.015],
}


def scan_n(n, n_theta=3, n_thetadot=3, T=4.0, dt=0.006):
    ll = TOTAL_LEN / n
    lm = TOTAL_MASS / n
    env = NPendCart(n, params=default_params(n, cart_mass=CART_MASS, link_mass=lm, link_len=ll),
                     force_limit=1e6)
    K, _, _ = env.lqr()
    grid = make_perturbation_grid(env, n_theta=n_theta, n_thetadot=n_thetadot,
                                   max_angle=0.15, max_rate=0.6)
    rows = []
    for dwell in DWELLS_BY_N.get(n, DWELLS):
        best_sr, best_freq = 0.0, float("nan")
        for Fmag in FMAGS:
            n_ok, freqs = 0, []
            for a, b, s0 in grid:
                ctrl = BangBangController(-K, dwell=dwell, F_mag=Fmag)
                res = rollout(env, ctrl, s0, dt=dt, T=T)
                if res["success"]:
                    n_ok += 1
                    freqs.append(res["switch_freq"])
            sr = n_ok / len(grid)
            if sr > best_sr:
                best_sr = sr
                best_freq = float(np.mean(freqs)) if freqs else float("nan")
        rows.append({"n": n, "dwell": dwell, "success_rate": best_sr, "switch_freq": best_freq})
    return rows, ll


def run(n_list=(1, 2, 3, 4, 5)):
    path = os.path.join(OUT_DIR, "critical_dwell.json")
    all_rows = json.load(open(path)) if os.path.exists(path) else []
    done = {r["n"] for r in all_rows}
    for n in n_list:
        if n in done:
            print(f"n={n} already scanned, skipping")
            continue
        t0 = time.time()
        rows, ll = scan_n(n)
        all_rows.extend(rows)
        with open(path, "w") as f:
            json.dump(all_rows, f, indent=2)
        crit = max([r["dwell"] for r in rows if r["success_rate"] > 0], default=float("nan"))
        print(f"n={n} link_len={ll:.2f} critical_dwell~{crit}  ({time.time()-t0:.1f}s)")
    return all_rows


if __name__ == "__main__":
    import sys as _sys
    ns = [int(x) for x in _sys.argv[1:]] if len(_sys.argv) > 1 else [1, 2, 3, 4, 5]
    run(ns)
