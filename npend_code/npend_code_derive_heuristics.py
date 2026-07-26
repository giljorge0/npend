"""
Distill the LQR bang-bang oracle (sign(-K @ s), the "ground truth" optimal switching
rule) into a SHALLOW DECISION TREE that only ever thresholds a single link angle or
link angular rate at a time -- i.e. rules a person could actually apply ("if link 1 is
leaning more than 5 degrees right, push right"), rather than a precise dot product over
every state variable.

This is imitation learning (behavior cloning) with a DAgger correction loop:
  1. Fit a tree on states sampled from a prior/random distribution, labeled by the oracle.
  2. Roll the TREE itself out in closed loop (not the oracle) -- this visits the states
     a tree-following human would actually encounter, including tree-induced drift the
     original random sample never covered.
  3. Label those newly-visited states with the oracle action and add them to the
     training set; refit. Repeat a few rounds.
This matters because a tree trained only on i.i.d. random states typically fails when
you actually run it closed-loop (classic compounding-error problem in imitation
learning) -- DAgger is the standard fix.

Output per n: the tree structure (JSON, directly evaluable in JS), a short list of
plain-English rules extracted from the tree (ordered by how much of the decision they
account for), and honest fidelity/closed-loop success numbers.
"""
import sys, os, json
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree

sys.path.insert(0, os.path.dirname(__file__))
from simulate import NPendCart, default_params
from control import rollout, BangBangController

TOTAL_LEN, TOTAL_MASS, CART_MASS = 2.5, 0.8, 2.0
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "out")


def make_env(n):
    return NPendCart(n, params=default_params(n, cart_mass=CART_MASS,
                                                link_mass=TOTAL_MASS / n, link_len=TOTAL_LEN / n),
                      force_limit=1e6)


def oracle_action(K, s):
    raw = -float(K @ s)
    return 1 if raw >= 0 else -1, raw


def sample_random_states(env, n_samples, rng, max_angle=0.35, max_rate=1.4, max_x=1.0, max_xdot=1.5):
    n = env.n
    dimQ = env.dim_q
    states = np.zeros((n_samples, 2 * dimQ))
    states[:, 1:dimQ] = rng.uniform(-max_angle, max_angle, size=(n_samples, n))
    states[:, dimQ + 1:] = rng.uniform(-max_rate, max_rate, size=(n_samples, n))
    states[:, 0] = rng.uniform(-max_x, max_x, size=n_samples)
    states[:, dimQ] = rng.uniform(-max_xdot, max_xdot, size=n_samples)
    return states


class TreeController:
    """Wraps a fitted sklearn tree as a bang-bang controller.
    Features = [th_1..n, thd_1..n, x, xdot] -- individual state variables only, so every
    split in the tree is a plain threshold on ONE physically-meaningful quantity a human
    could actually track (a link's tilt, a link's rotation rate, or how far off-center
    the cart/hand has drifted) rather than a precise weighted combination of all of them.
    """

    def __init__(self, clf, n, dwell, F_mag):
        self.clf = clf
        self.n = n
        self.dwell = dwell
        self.F_mag = F_mag
        self.reset()

    def reset(self):
        self._t_last = -1e9
        self._F = 0.0

    def feat(self, s):
        dimQ = self.n + 1
        return np.concatenate([s[1:dimQ], s[dimQ + 1:], [s[0]], [s[dimQ]]]).reshape(1, -1)

    def act(self, t, s):
        if self.dwell <= 0 or (t - self._t_last) >= self.dwell:
            pred = self.clf.predict(self.feat(s))[0]
            self._F = self.F_mag if pred > 0 else -self.F_mag
            self._t_last = t
        return self._F


def tree_to_json(clf, feature_names):
    tree_ = clf.tree_

    def recurse(node):
        if tree_.feature[node] == _tree.TREE_UNDEFINED:
            # leaf: class with highest count
            val = tree_.value[node][0]
            action = int(clf.classes_[np.argmax(val)])
            return {"leaf": True, "action": action, "n_samples": int(tree_.n_node_samples[node])}
        name = feature_names[tree_.feature[node]]
        thr = float(tree_.threshold[node])
        return {
            "leaf": False,
            "feature": name,
            "feature_idx": int(tree_.feature[node]),
            "threshold": thr,
            "left": recurse(tree_.children_left[node]),   # feature <= threshold
            "right": recurse(tree_.children_right[node]),  # feature > threshold
            "n_samples": int(tree_.n_node_samples[node]),
        }
    return recurse(0)


def humanize_feature(name):
    if name.startswith("th") and not name.startswith("thd"):
        i = name[2:]
        return f"link {i} angle"
    if name.startswith("thd"):
        i = name[3:]
        return f"link {i} angular rate"
    if name == "x":
        return "cart position"
    if name == "xdot":
        return "cart velocity"
    return name


def rules_from_json(node, path=None, rules=None, depth_limit=3):
    """Extract plain-English rules by walking root->leaf paths, most-samples-first."""
    if path is None:
        path = []
    if rules is None:
        rules = []
    if node["leaf"] or len(path) >= depth_limit:
        action_word = "PUSH RIGHT" if (not node["leaf"] and False) else None
        if node["leaf"]:
            action_word = "PUSH RIGHT" if node["action"] > 0 else "PUSH LEFT"
            conds = " AND ".join(path) if path else "(always)"
            rules.append((node["n_samples"], f"IF {conds} THEN {action_word}"))
        return rules
    fname = humanize_feature(node["feature"])
    if "angle" in fname:
        deg = node["threshold"] * 57.29578
        unit = "\u00b0"
        thr_display = deg
    elif fname == "cart position":
        unit = "m"
        thr_display = node["threshold"]
    elif fname == "cart velocity":
        unit = " m/s"
        thr_display = node["threshold"]
    else:
        unit = " rad/s"
        thr_display = node["threshold"]
    left_cond = f"{fname} \u2264 {thr_display:.2f}{unit}"
    right_cond = f"{fname} > {thr_display:.2f}{unit}"
    rules_from_json(node["left"], path + [left_cond], rules, depth_limit)
    rules_from_json(node["right"], path + [right_cond], rules, depth_limit)
    return rules


def dagger_distill(n, seed=0, n_rounds=8, n_init=3000, n_rollout_states=1000, max_depth=5):
    rng = np.random.default_rng(seed)
    env = make_env(n)
    K, A, B, P = env.lqr()
    feature_names = [f"th{i}" for i in range(1, n + 1)] + [f"thd{i}" for i in range(1, n + 1)] + ["x", "xdot"]

    X = sample_random_states(env, n_init, rng)
    y = np.array([oracle_action(K, s)[0] for s in X])
    Xf = np.array([np.concatenate([s[1:env.dim_q], s[env.dim_q + 1:], [s[0]], [s[env.dim_q]]]) for s in X])

    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, random_state=seed)
    clf.fit(Xf, y)

    F_mag = 15.0
    for r in range(n_rounds):
        tree_ctrl = TreeController(clf, n, dwell=0.01, F_mag=F_mag)
        new_states = []
        for _ in range(n_rollout_states // 20):
            s0 = np.zeros(2 * env.dim_q)
            dirs = rng.choice([-1.0, 1.0], size=n)
            a = rng.uniform(0.03, 0.3)
            b = rng.uniform(-1.0, 1.0)
            s0[1:env.dim_q] = a * dirs
            s0[env.dim_q + 1:] = b * dirs
            tree_ctrl.reset()
            s = s0.copy()
            dt = 0.006
            for step in range(int(4.0 / dt)):
                t = step * dt
                F = tree_ctrl.act(t, s)
                s = env.step(s, F, dt)
                if step % 5 == 0:
                    new_states.append(s.copy())
                if np.any(np.abs(s[1:env.dim_q]) > 1.0) or abs(s[0]) > 3.0:
                    break
        if new_states:
            Xnew = np.array(new_states)
            ynew = np.array([oracle_action(K, s)[0] for s in Xnew])
            Xnewf = np.array([np.concatenate([s[1:env.dim_q], s[env.dim_q + 1:], [s[0]], [s[env.dim_q]]]) for s in Xnew])
            Xf = np.vstack([Xf, Xnewf])
            y = np.concatenate([y, ynew])
            clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, random_state=seed)
            clf.fit(Xf, y)

    fidelity = float(clf.score(Xf, y))

    # closed-loop evaluation of the FINAL tree vs the oracle, on a held-out IC grid
    def eval_controller(ctrl_factory, dwell):
        n_ok = 0
        total = 0
        for a in np.linspace(-0.2, 0.2, 5):
            for b in np.linspace(-0.8, 0.8, 5):
                dirs = np.ones(n)
                s0 = np.zeros(2 * env.dim_q)
                s0[1:env.dim_q] = a * dirs
                s0[env.dim_q + 1:] = b * dirs
                ctrl = ctrl_factory()
                res = rollout(env, ctrl, s0, dt=0.005, T=6.0)
                total += 1
                if res["success"]:
                    n_ok += 1
        return n_ok / total

    tree_success = eval_controller(lambda: TreeController(clf, n, dwell=0.01, F_mag=F_mag), 0.01)
    oracle_success = eval_controller(lambda: BangBangController(-K, dwell=0.01, F_mag=F_mag), 0.01)

    tree_json = tree_to_json(clf, feature_names)
    rules = rules_from_json(tree_json, depth_limit=max_depth)
    rules.sort(key=lambda r: -r[0])
    rule_texts = [r[1] for r in rules]

    return {
        "n": n,
        "tree": tree_json,
        "feature_names": feature_names,
        "rules": rule_texts,
        "fidelity_to_oracle": fidelity,
        "tree_closed_loop_success": tree_success,
        "oracle_closed_loop_success": oracle_success,
        "F_mag": F_mag,
        "K": K.tolist(),
        "P": P.tolist(),
    }


if __name__ == "__main__":
    import sys as _sys
    ns = [int(a) for a in _sys.argv[1:]] or [1, 2, 3, 4, 5]
    out_path = os.path.join(OUT_DIR, "heuristics.json")
    existing = {}
    if os.path.exists(out_path):
        existing = json.load(open(out_path))
    for n in ns:
        print(f"distilling n={n} ...")
        res = dagger_distill(n)
        existing[str(n)] = res
        print(f"  fidelity={res['fidelity_to_oracle']:.3f}  "
              f"tree_success={res['tree_closed_loop_success']:.2f}  "
              f"oracle_success={res['oracle_closed_loop_success']:.2f}")
        for rtxt in res["rules"][:6]:
            print("   ", rtxt)
        json.dump(existing, open(out_path, "w"), indent=2)
    print("saved to", out_path)
