"""Python wrapper: same data objects and expression tuples as shared/core.py, C++ search core."""
import ctypes, numpy as np, os, subprocess
import core
from core import ev, V, UN, BI, CONST, subst, size, show
H = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(H, "libsearch.so")
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(H + "/search.cpp"):
    subprocess.check_call(f"g++ -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC -o {so} {H}/search.cpp", shell=True)
L = ctypes.CDLL(so); L.search.restype = ctypes.c_long
OPS = ["add", "sub", "mul", "exp", "sin", "cos", "sqrt", "sq", "inv", "neg"]
CFG = dict(pop=100, tour=4, kmax=5, maxsize=14, stall=3000, mode=0, lam=0.03, pterm=0.45)
L.set_seeds.restype = None
def code(e, names):
    """expression tuple -> postfix codes (inverse of tree)"""
    if e[0] == "v": return [names.index(e[1])]
    if e[0] == "c": return [len(names) + CONST.index(e[1])]
    return [x for a in e[1:] for x in code(a, names)] + [-1 - OPS.index(e[0])]
def set_seeds(terms, names, ps=0.3):
    c = [code(t, names) for t in terms]; n = np.array([len(x) for x in c] or [0], np.int32); f = np.array([v for x in c for v in x] or [0], np.int32)
    L.set_seeds(len(c), n.ctypes.data_as(ctypes.c_void_p), f.ctypes.data_as(ctypes.c_void_p), ctypes.c_double(ps))
def tree(code, names):
    st = []
    for a in code:
        if a >= 0: st.append(V(names[a]) if a < len(names) else ("c", CONST[a - len(names)]))
        elif a >= -3: b = st.pop(); st.append((OPS[-a - 1], st.pop(), b))
        else: st.append((OPS[-a - 1], st.pop()))
    return st[0]
def table(env, atoms, n):
    with np.errstate(all="ignore"): return np.array([ev(x, env) * np.ones(n) for x in atoms.values()] + [c * np.ones(n) for c in CONST])
def prep(data, atoms, h=20):
    """atoms: name -> raw expression. Returns the arrays the C++ core needs."""
    w = core.phi(h, data.sys.dt)[0]; (e1, P1, y1, n1), (e2, P2, y2, n2) = data.tr, data.va
    st = np.r_[(P1 != 0).argmax(1) - 1, (P2 != 0).argmax(1) - 1 + n1]  # phi vanishes at its end points
    return np.ascontiguousarray(np.hstack([table(e1, atoms, n1), table(e2, atoms, n2)])), st.astype(np.int32), w.copy(), np.r_[y1, y2], len(y1)
def evosearch(data, atoms, budget, seed, groups=None, checkpoints=(), hit=1e-16, cfg=None):
    c = {**CFG, **(cfg or {})}; X, st, w, y, ntr = prep(data, atoms); names = list(atoms)
    groups = groups or [names]; gi = np.array([names.index(v) for g in groups for v in g], np.int32); gs = np.r_[0, np.cumsum([len(g) for g in groups])].astype(np.int32)
    ic = np.array([c[k] for k in ("pop", "tour", "kmax", "maxsize", "stall", "mode")], np.int32); dc = np.array([c["lam"], c["pterm"]])
    cp = np.array(sorted(checkpoints), np.int64); nv = np.full(len(cp), np.nan); T = np.zeros(400, np.int32); LL = np.zeros(20, np.int32); C = np.zeros(20); K = ctypes.c_int(); E = np.zeros(5)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    t = L.search(len(names), X.shape[1], p(X), len(y), ntr, p(st), len(w), p(w), p(y), len(groups), p(gs), p(gi), p(ic), p(dc), ctypes.c_long(budget), ctypes.c_ulong(seed), ctypes.c_double(hit), len(cp), p(cp), p(nv), p(T), p(LL), p(C), ctypes.byref(K), p(E))
    k = K.value; o = np.r_[0, np.cumsum(LL[:k])]; terms = [tree(T[o[i]:o[i + 1]], names) for i in range(k)]
    return dict(hit=t, terms=[("c", 1.0)] + terms, coef=C[:k + 1].copy(), tr=E[0], val=E[1], bad=E[2] / max(E[3], 1), dup=E[4] / max(E[3], 1), evals=int(E[3]), curve=nv)
def ood(m, data, atoms):
    """relative error of the right-hand side on wider initial conditions, computed by the independent Python evaluator"""
    n = len(data.te_y); env = dict(data.te_env)
    with np.errstate(all="ignore"):
        env.update({k: ev(x, data.te_env) * np.ones(n) for k, x in atoms.items()}); p = sum(w * ev(t, env) for t, w in zip(m["terms"], m["coef"])) * np.ones(n)
    return float(min(9, np.sqrt(np.nan_to_num((p - data.te_y)**2, nan=1e6, posinf=1e6).mean() / (data.te_y**2).mean())))
def eqs(m): return " + ".join(f"{w:.4g}*{show(t)}" for t, w in zip(m["terms"], m["coef"]) if abs(w) > 1e-9)
