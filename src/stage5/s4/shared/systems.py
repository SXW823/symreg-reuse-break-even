"""System families. Every family has several structurally different laws, not just new parameters."""
import numpy as np
from core import System, V
def sub(a, b): return ("sub", V(a), V(b))
def chain(name, F, useful, amp=0.8, N=5):
    # bond coordinate r = q[n]-q[n+1]; dp_n = F(r_{n-1}) - F(r_n)
    def rhs(t, y): q, p = y[:N], y[N:]; f = F(q - np.roll(q, -1)); return np.r_[p, np.roll(f, 1) - f]
    names = [f"q{i}" for i in range(N)] + [f"p{i}" for i in range(N)]
    ic = lambda r, wide: np.r_[r.uniform(-1, 1, N) * amp * (1.25 if wide else 1), r.uniform(-1, 1, N) * amp * (1.25 if wide else 1) + r.uniform(-.5, .5)]
    return System(name, "chain", names, rhs, N + 2, lambda e: F(e["q1"] - e["q2"]) - F(e["q2"] - e["q3"]), ic, useful=useful)
bond = {"r1": sub("q1", "q2"), "r2": sub("q2", "q3")}
def central(name, F, useful):
    def rhs(t, y): r = np.hypot(y[0], y[1]); return np.r_[y[2], y[3], F(r) * y[0], F(r) * y[1]]
    def ic(r, wide):
        R = r.uniform(.7, 1.6) * (1.15 if wide else 1); a = r.uniform(0, 2 * np.pi); v = np.sqrt(abs(F(R)) * R * R) * r.uniform(.8, 1.15) * r.choice([-1, 1]); b = a + np.pi / 2 + r.uniform(-.25, .25)
        return np.array([R * np.cos(a), R * np.sin(a), v * np.cos(b), v * np.sin(b)])
    return System(name, "central", ["x", "y", "u", "w"], rhs, 2, lambda e: F(np.hypot(e["x"], e["y"])) * e["x"], ic, useful=useful)
R2 = ("add", ("sq", V("x")), ("sq", V("y")))
rad = {"rad": ("sqrt", R2)}
def phase(name, F, useful, N=3):
    w = np.array([.3, -.2, .5])
    def rhs(t, y): d = y[None, :] - y[:, None]; return w + F(d).sum(1) - F(0.)
    return System(name, "phase", ["a", "b", "c"], rhs, 0, lambda e: w[0] + F(e["b"] - e["a"]) + F(e["c"] - e["a"]), lambda r, wide: r.uniform(-1.2, 1.2, 3) * (1.25 if wide else 1), T=4., useful=useful)
dph = {"d1": sub("b", "a"), "d2": sub("c", "a")}
def popul(name, H, a, b, m, useful):
    # prey x: x(1-x/2) - a H(x) y ; predator y: b H(x) y - m y ; target = prey
    def rhs(t, z): x, y = z; h = H(x); return np.r_[x * (1 - .5 * x) - a * h * y, b * h * y - m * y]
    return System(name, "population", ["x", "y"], rhs, 0, lambda e: e["x"] * (1 - .5 * e["x"]) - a * H(e["x"]) * e["y"], lambda r, wide: r.uniform(.3, 1.6, 2) * (1.2 if wide else 1), T=6., useful=useful)
def vortex(name, F, useful):
    # two unequal point vortices plus a tracer (x,y); target dx
    def rhs(t, z):
        P = z.reshape(3, 2); G = np.array([1., .6, 0.]); d = P[:, None] - P[None]; r2 = (d**2).sum(-1); np.fill_diagonal(r2, 1.); f = F(np.sqrt(r2)) * G; np.fill_diagonal(f, 0.)
        return np.c_[-(f * d[..., 1]).sum(1), (f * d[..., 0]).sum(1)].ravel()
    def ic(r, wide):
        while True:
            P = r.uniform(-1.4, 1.4, (3, 2)) * (1.15 if wide else 1); d = P[[0, 0, 1]] - P[[1, 2, 2]]
            if np.hypot(*d.T).min() > .7: return P.ravel()
    def tr(e): r1 = np.hypot(e["x"] - e["x1"], e["y"] - e["y1"]); r2 = np.hypot(e["x"] - e["x2"], e["y"] - e["y2"]); return -F(r1) * (e["y"] - e["y1"]) - .6 * F(r2) * (e["y"] - e["y2"])
    return System(name, "vortex", ["x1", "y1", "x2", "y2", "x", "y"], rhs, 4, tr, ic, T=4., useful=useful)
dv = {"dy1": sub("y", "y1"), "dy2": sub("y", "y2"), "s1": ("sqrt", ("add", ("sq", sub("x", "x1")), ("sq", sub("y", "y1")))), "s2": ("sqrt", ("add", ("sq", sub("x", "x2")), ("sq", sub("y", "y2"))))}
def relat(name, F, useful):
    # momentum variable p, velocity p/sqrt(1+p^2), force F(x) with velocity-dependent drag
    g = lambda p: p / np.sqrt(1 + p * p)
    def rhs(t, z): x, p = z; return np.r_[g(p), F(x) - .3 * g(p)]
    return System(name, "relativistic", ["x", "p"], rhs, 1, lambda e: F(e["x"]) - .3 * g(e["p"]), lambda r, wide: r.uniform(-2, 2, 2) * (1.2 if wide else 1), T=8., useful=useful)
gam = {"gi": ("inv", ("sqrt", ("add", ("c", 1.), ("sq", V("p")))))}
ex = lambda k: (lambda r: np.exp(k * r))
def all_systems():
    S = [chain("toda", lambda r: np.exp(r), bond), chain("toda_soft", lambda r: np.exp(.5 * r) * 1.5, bond), chain("fput_a", lambda r: r + .5 * r**2, bond), chain("fput_b", lambda r: r + r**3, bond, .7),
         chain("sine_chain", lambda r: 1.3 * np.sin(r), bond), chain("morse", lambda r: np.exp(2 * r) - np.exp(r), bond, .5)]
    S += [central(n, F, rad) for n, F in {"kepler": lambda r: -1 / r**3, "inv_cube": lambda r: -.8 / r**2, "yukawa": lambda r: -1.5 * np.exp(-r) / r, "log_pot": lambda r: -1.2 / r, "softened": lambda r: -r + .2 * r**2, "expwell": lambda r: -np.exp(-.5 * r)}.items()]
    S += [phase(n, F, dph) for n, F in {"kuramoto": lambda d: .7 * np.sin(d), "kuramoto2": lambda d: .6 * np.sin(2 * d), "cubic_sync": lambda d: .5 * d - .2 * d**3, "exp_sync": lambda d: .5 * d * np.exp(-d * d)}.items()]
    S += [popul("holling2", lambda x: x / (1 + x), 1.4, 1.5, .5, {"h": ("mul", V("x"), ("inv", ("add", ("c", 1.), V("x"))))}), popul("holling3", lambda x: x * x / (1 + x * x), 1.4, 1.6, .5, {"h": ("mul", ("sq", V("x")), ("inv", ("add", ("c", 1.), ("sq", V("x")))))}),
          popul("ivlev", lambda x: 1 - np.exp(-x), 1.4, 1.5, .6, {"h": ("exp", ("neg", V("x")))}), popul("sqrt_resp", lambda x: np.sqrt(np.abs(x)), .8, .9, .6, {"h": ("sqrt", V("x"))})]
    S += [vortex(n, F, dv) for n, F in {"vortex": lambda r: 1 / r**2, "qg_vortex": lambda r: np.exp(-r) / r, "sqg_vortex": lambda r: 1 / r**3, "gauss_vortex": lambda r: np.exp(-r * r)}.items()]
    S += [relat(n, F, gam) for n, F in {"rel_osc": lambda x: -x, "rel_pend": lambda x: -np.sin(x), "rel_duff": lambda x: x - x**3}.items()]
    return S
