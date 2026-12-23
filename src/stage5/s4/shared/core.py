"""Shared core: systems, expression grammar, budgeted search. numpy + scipy only.

Budget unit = one candidate term evaluated on the data (duplicates and invalid terms are charged too).
All groups search the SAME closure (same operators, raw variables can build everything);
a representation only adds named atoms, i.e. it changes the search prior, not what is expressible.
Targets are always derivatives of RAW variables, so every group is scored in the same space.
"""
import numpy as np, warnings
from scipy.integrate import solve_ivp
warnings.filterwarnings("ignore")

# ---------- expressions: nested tuples ('v',name) ('c',value) (op,a[,b]) ----------
UN = {"exp": lambda a: np.exp(np.clip(a, -30, 30)), "sin": np.sin, "cos": np.cos, "sqrt": lambda a: np.sqrt(np.abs(a)),
      "sq": lambda a: a * a, "inv": lambda a: 1.0 / a, "neg": lambda a: -a}
BI = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}
CONST = (0.5, 1.0, 2.0)

def ev(e, env):
    o = e[0]
    if o == "v": return env[e[1]]
    if o == "c": return np.float64(e[1])
    if o in UN: return UN[o](ev(e[1], env))
    return BI[o](ev(e[1], env), ev(e[2], env))

def size(e): return 1 if e[0] in "vc" else 1 + sum(size(x) for x in e[1:])
def show(e):
    o = e[0]
    if o in "vc": return str(e[1])
    if o in UN: return f"{o}({show(e[1])})"
    return "(" + show(e[1]) + {"add": "+", "sub": "-", "mul": "*"}[o] + show(e[2]) + ")"
def subst(e, defs):
    if e[0] == "v": return defs.get(e[1], e)
    return e if e[0] == "c" else (e[0],) + tuple(subst(x, defs) for x in e[1:])
V = lambda n: ("v", n)

class Grammar:
    """Random expressions over atoms. atoms: dict name -> definition in raw variables."""
    def __init__(self, atoms, p_leaf=0.45, p_un=0.4, max_depth=5):
        self.names = list(atoms); self.atoms = atoms; self.pl, self.pu, self.md = p_leaf, p_un, max_depth
        self.un = list(UN); self.bi = list(BI)
    def leaf(self, r):
        return ("c", CONST[r.integers(3)]) if r.random() < 0.1 else V(self.names[r.integers(len(self.names))])
    def sample(self, r, d=0):
        if d >= self.md or r.random() < (0.25 if d == 0 else self.pl): return self.leaf(r)
        if r.random() < self.pu: return (self.un[r.integers(len(self.un))], self.sample(r, d + 1))
        return (self.bi[r.integers(len(self.bi))], self.sample(r, d + 1), self.sample(r, d + 1))
    def mutate(self, e, r):
        if r.random() < 0.3 or e[0] in "vc":
            u = r.random()
            if u < 0.4: return self.sample(r, 2)
            if u < 0.7: return (self.un[r.integers(len(self.un))], e)
            return (self.bi[r.integers(len(self.bi))], e, self.sample(r, 3))
        i = r.integers(1, len(e)); return e[:i] + (self.mutate(e[i], r),) + e[i + 1:]

# ---------- data ----------
class System:
    """rhs(t,y)->dy ; names of raw variables ; target = index whose derivative is sought ; truth(env) ; ic(r, wide)"""
    def __init__(s, name, family, names, rhs, target, truth, ic, T=5.0, dt=0.02, useful=None, drop=None):
        s.name, s.family, s.names, s.rhs, s.target, s.truth, s.ic, s.T, s.dt = name, family, names, rhs, target, truth, ic, T, dt
        s.useful = useful or {}      # hand-designed variables: name -> expression in raw variables
    def traj(s, r, wide=False):
        for _ in range(50):
            y0 = s.ic(r, wide); t = np.arange(0, s.T, s.dt)
            z = solve_ivp(s.rhs, (0, s.T), y0, t_eval=t, rtol=1e-8, atol=1e-8)
            if z.success and z.y.shape[1] == len(t) and np.abs(z.y).max() < 1e3: return z.y.T
        raise RuntimeError("no valid trajectory: " + s.name)

def phi(h, dt):
    s = np.linspace(-1, 1, 2 * h + 1); return (1 - s**2) ** 4 * dt, 8 * s * (1 - s**2) ** 3 / h  # second = -phi' * dt... see weak()

class Data:
    def __init__(d, sys, seed, ntr=6, nva=3, sigma=0.0, h=20, step=6):
        r = np.random.default_rng([seed, 1]); d.sys = sys
        clean = [sys.traj(r) for _ in range(ntr + nva)]
        sd = np.vstack(clean[:ntr]).std(0) + 1e-12
        noisy = [y + sigma * sd * r.normal(size=y.shape) for y in clean]
        d.tr, d.va = d.weak(noisy[:ntr], h, step), d.weak(noisy[ntr:], h, step)
        wide = np.vstack([sys.traj(r, wide=True)[::10] for _ in range(4)])   # clean, wider initial conditions: scoring only
        d.te_env = {n: wide[:, i] for i, n in enumerate(sys.names)}; d.te_y = sys.truth(d.te_env) * np.ones(len(wide))
    def weak(d, ys, h, step):
        w, dw = phi(h, d.sys.dt); L = 2 * h + 1; rows = []; off = 0; y = []
        n = sum(len(z) for z in ys); idx = []
        for z in ys:
            for i in range(0, len(z) - L + 1, step): idx.append(off + i); y.append(dw @ z[i:i + L, d.sys.target])
            off += len(z)
        P = np.zeros((len(idx), n), np.float64)
        for k, i in enumerate(idx): P[k, i:i + L] = w
        A = np.vstack(ys); return {n: A[:, i] for i, n in enumerate(d.sys.names)}, P, np.array(y), n

# ---------- budgeted search ----------
def features(terms, env, P, n):
    F = np.empty((n, len(terms)))
    with np.errstate(all="ignore"):
        for k, t in enumerate(terms): F[:, k] = ev(t, env)
    bad = ~np.isfinite(F).all(0) | (np.abs(np.nan_to_num(F, nan=1e9, posinf=1e9, neginf=1e9)).max(0) > 1e6)
    F[:, bad] = 0; return P @ F, bad

def omp(A, y, k):
    s = np.sqrt((A * A).sum(0)) + 1e-300; Q = A / s; act = []; r = y.copy(); path = []
    for _ in range(k):
        c = np.abs(Q.T @ r); c[act] = 0; j = int(c.argmax())
        if c[j] < 1e-12: break
        act.append(j); w = np.linalg.lstsq(Q[:, act], y, rcond=1e-10)[0]; r = y - Q[:, act] @ w; path.append((list(act), w / s[act]))
    return path

def search(data, atoms, budget, seed, batch=64, pool_max=150, kmax=5, checkpoints=(), c=2.0, seeds_terms=()):
    """atoms: name -> raw expression. Returns {checkpoint: result}. Same algorithm and settings for every group."""
    r = np.random.default_rng([seed, 2]); g = Grammar(atoms)
    envs = []
    for env, P, y, n in (data.tr, data.va):
        e = dict(env)
        with np.errstate(all="ignore"): e.update({k: ev(x, env) * np.ones(n) for k, x in atoms.items()})
        envs.append((e, P, y, n))
    (etr, Ptr, ytr, ntr), (eva, Pva, yva, nva) = envs
    terms, Atr, Ava, seen = [], np.empty((len(ytr), 0)), np.empty((len(yva), 0)), set()
    used = 0; best = None; out = {}; cps = sorted(set(checkpoints) | {budget}); res = ytr.copy()
    queue = list(seeds_terms)
    while used < budget:
        nxt = next(q for q in cps if q > used); b = min(batch, nxt - used); new = []
        for _ in range(b):
            if queue: e = queue.pop(0)
            elif best and r.random() < 0.4: e = g.mutate(best["terms"][r.integers(len(best["terms"]))], r)
            else: e = g.sample(r)
            new.append(e)
        used += b
        new = [e for e in dict.fromkeys(new) if e not in seen and size(e) <= 14]; seen.update(new)
        if new:
            F, bad = features(new, etr, Ptr, ntr); G, bad2 = features(new, eva, Pva, nva); ok = ~(bad | bad2) & ((F * F).sum(0) > 1e-20)
            terms += [t for t, o in zip(new, ok) if o]; Atr = np.hstack([Atr, F[:, ok]]); Ava = np.hstack([Ava, G[:, ok]])
        if len(terms) > pool_max:
            Q = Atr / np.sqrt((Atr * Atr).sum(0)); s = np.maximum(np.abs(Q.T @ ytr) / np.linalg.norm(ytr), np.abs(Q.T @ res) / (np.linalg.norm(res) + 1e-300))
            if best:
                bt = set(best["terms"]); s[[i for i, t in enumerate(terms) if t in bt]] = 9
            k = np.sort(np.argsort(-s)[:pool_max]); terms = [terms[i] for i in k]; Atr, Ava = Atr[:, k], Ava[:, k]
        if terms:
            path = omp(Atr, ytr, kmax); vv = (yva**2).mean()
            er = np.array([((yva - Ava[:, a] @ w) ** 2).mean() / vv for a, w in path])
            if len(er):
                i = int(np.where(er <= c * er.min() + 1e-7)[0][0]); a, w = path[i]
                cand = dict(terms=[terms[j] for j in a], coef=w, val=float(er[i]))
                if best is None or cand["val"] < best["val"] * (1.0 if len(a) <= len(best["terms"]) else 0.8): best = cand
                bi = [terms.index(t) for t in best["terms"] if t in terms]
                if len(bi) == len(best["terms"]): res = ytr - Atr[:, bi] @ best["coef"]
        if used in cps: out[used] = score(best, data, atoms)
    return out

def score(m, data, atoms):
    if m is None: return dict(ok=False, err=1.0, k=0, comp=0, val=1.0, eq="")
    env = dict(data.te_env); n = len(data.te_y)
    with np.errstate(all="ignore"):
        env.update({k: ev(x, data.te_env) * np.ones(n) for k, x in atoms.items()})
        p = sum(w * ev(t, env) for t, w in zip(m["terms"], m["coef"])) * np.ones(n)
    e = float(np.sqrt(np.nan_to_num((p - data.te_y) ** 2, nan=1e6, posinf=1e6).mean() / (data.te_y**2).mean()))
    raw = [subst(t, atoms) for t in m["terms"]]
    return dict(terms=m["terms"], coef=np.array(m["coef"]), ok=e < 0.02, err=min(e, 9.0), k=len(raw), comp=sum(map(size, raw)), val=m["val"], eq=" + ".join(f"{w:.4g}*{show(t)}" for t, w in zip(m["terms"], m["coef"])))
