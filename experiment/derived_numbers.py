"""Figures quoted in the paper that analyze8.py does not print. usage: derived_numbers.py results"""
import sys, os; D = sys.argv[1]; sys.argv = ['analyze8.py', D, os.devnull]
from analyze8 import R, CAPS, table, units, auc, _t, np
for g in ('S1', 'S2'):
    for cap in CAPS[1:]:
        a = table(g, cap); d = a[:, 1] - a[:, 2]; o = np.sort(d)[::-1]
        print(f'{g} cap {cap}: saving per law, block median {np.median(d):.0f}, mean {d.mean():.0f}; share of the 2 / 3 largest blocks {o[:2].sum()/d.sum():.3f} / {o[:3].sum()/d.sum():.3f}')
    a = table(g, 256000); e = (a[:, 1] - a[:, 2]) - (a[:, 4] - a[:, 5]); h = _t.ppf(.975, 23) * e.std(ddof=1) / 24**.5
    print(f'{g} saving beyond variable finding {e.mean():.0f} [{e.mean()-h:.0f}, {e.mean()+h:.0f}]')
    v = [auc(g, 'alone', N).mean() for N in range(1, 41)]; f = next(i for i, x in enumerate(v) if x > 0)
    print(f'{g} success-rate metric: first positive at N={f+1} ({v[f-1]:+.1f} at N={f}, {v[f]:+.1f} at N={f+1}), positive at every N from there to 40: {min(v[f:]) > 0}')
for g in ('central', 'chain', 'phase'): a = table(g, 256000); d = a[:, 1] - a[:, 2]; print(f'{g}: share of the largest law {d.max()/d.sum():.3f}')
for g in ('S1', 'S2', 'U1', 'U2'):
    a = table(g, 256000); d = a[:, 1] - a[:, 2]; r = [R[n, 'reuse', s]['how'].startswith('library') for u in units(g) for n, s, _ in u]
    print(f'{g}: library accepted for {sum(r)} of {len(r)} test laws; blocks with positive / negative saving {(d > 1e-9).sum()} / {(d < -1e-9).sum()}')
