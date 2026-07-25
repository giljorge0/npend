"""
Symbolic derivation of the n-link inverted pendulum on a cart.

Generalized coordinates: q = [x, th_1, th_2, ..., th_n]
  x       : cart position (m)
  th_i    : ABSOLUTE angle of link i from the upward vertical (rad)
            th_i = 0  ->  link i points straight up (this is the equilibrium we balance)

Kinematics (serial chain, each link a uniform rod of length l_i, mass m_i,
pivoted at the end of the previous link):

  joint_0 = (x, 0)                      # cart
  joint_i = joint_{i-1} + l_i*(sin th_i, cos th_i)
  com_i   = joint_{i-1} + (l_i/2)*(sin th_i, cos th_i)

This "absolute angle" parametrization is the one used in most of the classical
n-link cart-pole papers (e.g. the general N-level model referenced in the
triple-pendulum LQR literature) because the mass matrix stays nicely structured
and it makes the n -> n+1 recursion trivial to generate with a computer algebra
system instead of re-deriving Lagrange's equations by hand every time.

For a given n this script builds the Lagrangian, differentiates it, and spits
out three numpy-callable functions:

    M(q)          -> (n+1)x(n+1) mass matrix
    Cqd(q, qd)     -> (n+1) vector of Coriolis/centrifugal terms (already includes qd)
    G(q)          -> (n+1) vector of gravity terms

so that the equations of motion are

    M(q) qdd + Cqd(q, qd) + G(q) = [F, 0, 0, ..., 0]^T

The resulting functions are cached to disk (as compiled numpy functions via
sympy.lambdify + dill-free pickling of the generating source) so that re-runs
for a given n don't re-do the symbolic algebra, which gets slow for n >= 5.
"""
import os
import pickle
import sympy as sp

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def derive(n: int):
    """Derive symbolic EOM for an n-link cart-pole. Returns dict of sympy objects."""
    t = sp.symbols("t")
    x = sp.Function("x")(t)
    thetas = [sp.Function(f"th{i}")(t) for i in range(1, n + 1)]

    M_cart, g = sp.symbols("M_cart g", positive=True)
    m = sp.symbols(f"m1:{n+1}", positive=True)
    l = sp.symbols(f"l1:{n+1}", positive=True)

    xdot = x.diff(t)
    thdots = [th.diff(t) for th in thetas]

    # joint / COM positions
    joints_x = [x]
    joints_y = [sp.Integer(0)]
    for i in range(n):
        jx = joints_x[-1] + l[i] * sp.sin(thetas[i])
        jy = joints_y[-1] + l[i] * sp.cos(thetas[i])
        joints_x.append(jx)
        joints_y.append(jy)

    com_x = []
    com_y = []
    for i in range(n):
        cx = joints_x[i] + (l[i] / 2) * sp.sin(thetas[i])
        cy = joints_y[i] + (l[i] / 2) * sp.cos(thetas[i])
        com_x.append(cx)
        com_y.append(cy)

    # kinetic energy
    T = sp.Rational(1, 2) * M_cart * xdot**2
    for i in range(n):
        vx = sp.diff(com_x[i], t)
        vy = sp.diff(com_y[i], t)
        I_i = m[i] * l[i] ** 2 / 12  # uniform rod about its own COM
        T += sp.Rational(1, 2) * m[i] * (vx**2 + vy**2) + sp.Rational(1, 2) * I_i * thdots[i] ** 2
    T = sp.expand(T)

    # potential energy
    V = sum(m[i] * g * com_y[i] for i in range(n))

    L = sp.simplify(T - V)

    qs = [x] + thetas
    qdots = [xdot] + thdots

    # Lagrange's equations -> gives M qdd + rest = F_generalized
    eqs = []
    for qi, qdi in zip(qs, qdots):
        dL_dqdot = sp.diff(L, qdi)
        d_dt = sp.diff(dL_dqdot, t)
        dL_dq = sp.diff(L, qi)
        eqs.append(sp.simplify(d_dt - dL_dq))

    # replace Derivative(x(t),t,t) etc with algebraic symbols to extract mass matrix
    x_s, xd_s, xdd_s = sp.symbols("x xd xdd")
    th_s = sp.symbols(f"th1:{n+1}")
    thd_s = sp.symbols(f"thd1:{n+1}")
    thdd_s = sp.symbols(f"thdd1:{n+1}")

    subs_map = {}
    subs_map[sp.diff(x, t, 2)] = xdd_s
    subs_map[sp.diff(x, t)] = xd_s
    subs_map[x] = x_s
    for i in range(n):
        subs_map[sp.diff(thetas[i], t, 2)] = thdd_s[i]
        subs_map[sp.diff(thetas[i], t)] = thd_s[i]
        subs_map[thetas[i]] = th_s[i]

    eqs_alg = [sp.expand(e.subs(subs_map)) for e in eqs]

    q_sym = [x_s] + list(th_s)
    qd_sym = [xd_s] + list(thd_s)
    qdd_sym = [xdd_s] + list(thdd_s)

    # mass matrix = Jacobian of eqs wrt qdd
    Mmat = sp.Matrix([[sp.diff(e, qdd) for qdd in qdd_sym] for e in eqs_alg])
    rest = sp.Matrix(eqs_alg) - Mmat * sp.Matrix(qdd_sym)  # Coriolis + gravity, no qdd left
    rest = sp.simplify(rest)

    params = (M_cart, g) + m + l
    return {
        "n": n,
        "q_sym": q_sym,
        "qd_sym": qd_sym,
        "qdd_sym": qdd_sym,
        "M": Mmat,
        "rest": rest,  # Cqd(q,qd) + G(q), i.e. everything except M*qdd
        "params": params,
    }


def build_numeric(n: int, force_rebuild=False):
    """Lambdify M(q,params) and rest(q,qd,params) for numeric use, with disk cache."""
    cache_file = os.path.join(CACHE_DIR, f"dyn_n{n}.pkl")
    if os.path.exists(cache_file) and not force_rebuild:
        with open(cache_file, "rb") as f:
            src = pickle.load(f)
    else:
        d = derive(n)
        M_func = sp.lambdify(d["q_sym"] + list(d["params"]), d["M"], "numpy")
        rest_func = sp.lambdify(d["q_sym"] + d["qd_sym"] + list(d["params"]), d["rest"], "numpy")
        src = {"n": n, "M_src": None, "rest_src": None}
        # store the lambdify callables directly via dill-less pickle is not possible for lambdas,
        # so we regenerate them fresh each process from the symbolic cache of the (q,rest) exprs.
        with open(cache_file, "wb") as f:
            pickle.dump({"n": n, "d": d}, f)
        return M_func, rest_func, d

    d = src["d"]
    M_func = sp.lambdify(d["q_sym"] + list(d["params"]), d["M"], "numpy")
    rest_func = sp.lambdify(d["q_sym"] + d["qd_sym"] + list(d["params"]), d["rest"], "numpy")
    return M_func, rest_func, d


if __name__ == "__main__":
    import time
    for n in [1, 2, 3]:
        t0 = time.time()
        M_func, rest_func, d = build_numeric(n, force_rebuild=True)
        print(f"n={n} derived in {time.time()-t0:.2f}s, M shape sym {d['M'].shape}")
