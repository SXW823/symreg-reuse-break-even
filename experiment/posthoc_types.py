"""Post-hoc checks, not part of the locked analysis. usage: posthoc_types.py results
1. Break-even intervals of the three system types when the 5 training sets are resampled together with the 12 test laws.
2. Recorded wall time per charged evaluation for each arm."""
import sys, os, collections; D = sys.argv[1]; sys.argv = ['analyze8.py', D, os.devnull]
from analyze8 import R, CAPS, units, cb, cost, np, inf
rng = np.random.default_rng(8)
for g in ('central', 'chain', 'phase'):
    U = units(g)
    for cap in CAPS:
        C = np.array([cb(U[0][k][2], cap) for k in range(5)], float)
        d = np.array([[cost(R[n, 'alone', ''], cap) - cost(R[n, 'reuse', s], cap) for n, s, _ in u] for u in U], float)
        i, j = rng.integers(12, size=(20000, 12)), rng.integers(5, size=(20000, 5))
        m = d[i[:, :, None], j[:, None, :]].mean((1, 2)); k = C[j].mean(1); N = np.where(m > 0, k / np.where(m > 0, m, 1), inf)
        lo, hi = np.percentile(N, [2.5, 97.5], method='nearest')
        print(f'{g:8s} cap {cap:8d}  C_b per set {C.astype(int).tolist()}  N* {C.mean()/d.mean():.1f} [{lo:.1f}, {hi:.1f}]')
w = collections.defaultdict(lambda: [0., 0.])
for (n, arm, s), r in R.items(): w[arm][0] += r['wall']; w[arm][1] += r['hit'] if r['ok'] else 1e6
print('microseconds per charged evaluation:', {a: round(x / e * 1e6, 1) for a, (x, e) in w.items()})
