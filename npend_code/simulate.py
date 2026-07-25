import numpy as np
from scipy.linalg import solve_continuous_are
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from derive_dynamics import build_numeric

G_ACC = 9.81


def default_params(n, cart_mass=1.5, link_mass=0.15, link_len=0.5):
    """(M_cart, g, m1..mn, l1..ln) tuple matching the symbolic 'params' order."""
    m = [link_mass] * n
    l = [link_len] * n
    return (cart_mass, G_ACC) + tuple(m) + tuple(l)


class NPendCart:
    """
    General n-link cart-pole. State s = [x, th_1..th_n, xd, thd_1..thd_n]  (len 2n+2)
    Equilibrium (all upright, at rest) is s = 0.
    Action: scalar horizontal force F on the cart (N).
    """

    def __init__(self, n, params=None, force_limit=25.0):
        self.n = n
        self.dim_q = n + 1
        self.M_func, self.rest_func, self.d = build_numeric(n)
        self.params = params if params is not None else default_params(n)
        self.force_limit = force_limit

    def accel(self, q, qd, F):
        Mmat = np.array(self.M_func(*q, *self.params), dtype=float)
        rest = np.array(self.rest_func(*q, *qd, *self.params), dtype=float).flatten()
        Fvec = np.zeros(self.dim_q)
        Fvec[0] = F
        qdd = np.linalg.solve(Mmat, Fvec - rest)
        return qdd

    def deriv(self, s, F):
        q = s[: self.dim_q]
        qd = s[self.dim_q :]
        qdd = self.accel(q, qd, F)
        return np.concatenate([qd, qdd])

    def step(self, s, F, dt):
        """RK4 integration step."""
        F = float(np.clip(F, -self.force_limit, self.force_limit))
        k1 = self.deriv(s, F)
        k2 = self.deriv(s + 0.5 * dt * k1, F)
        k3 = self.deriv(s + 0.5 * dt * k2, F)
        k4 = self.deriv(s + dt * k3, F)
        return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # ---------- linearization about the upright equilibrium ----------
    def linearize(self, eps=1e-5):
        dim_q = self.dim_q
        n_s = 2 * dim_q
        s0 = np.zeros(n_s)

        def f(s, F):
            return self.deriv(s, F)

        A = np.zeros((n_s, n_s))
        for i in range(n_s):
            ds = np.zeros(n_s)
            ds[i] = eps
            fp = f(s0 + ds, 0.0)
            fm = f(s0 - ds, 0.0)
            A[:, i] = (fp - fm) / (2 * eps)

        B = np.zeros((n_s, 1))
        fp = f(s0, eps)
        fm = f(s0, -eps)
        B[:, 0] = (fp - fm) / (2 * eps)
        return A, B

    def lqr(self, Q=None, R=None):
        A, B = self.linearize()
        n_s = A.shape[0]
        if Q is None:
            Q = np.eye(n_s)
            Q[0, 0] = 1.0  # cart position
            for i in range(1, self.dim_q):
                Q[i, i] = 30.0 * i  # weight higher links' angle more (they're harder)
        if R is None:
            R = np.array([[0.05]])
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
        return K.flatten(), A, B

    def fastest_unstable_freq(self):
        """Natural frequency (rad/s) of the fastest unstable mode of the linearized,
        UNCONTROLLED system -- used as a proxy for the reaction-time budget available:
        roughly, you need to react faster than ~1/omega to catch the fall."""
        A, B = self.linearize()
        eigs = np.linalg.eigvals(A)
        unstable = eigs[eigs.real > 1e-6]
        if len(unstable) == 0:
            return 0.0
        # dominant (largest real part) unstable eigenvalue's magnitude sets the timescale
        dom = unstable[np.argmax(unstable.real)]
        return abs(dom)


if __name__ == "__main__":
    for n in [1, 2, 3]:
        env = NPendCart(n)
        K, A, B = env.lqr()
        omega = env.fastest_unstable_freq()
        print(f"n={n}  LQR gain norm={np.linalg.norm(K):.2f}  fastest unstable rate={omega:.3f} 1/s "
              f"-> natural timescale ~{1/omega:.3f} s")
