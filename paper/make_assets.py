"""Figure 2 and the result tables of the paper, computed from the stored runs. usage: python paper/make_assets.py   (from the repository root)"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); RUNS = ROOT + '/experiment/results'
sys.path.insert(0, ROOT + '/experiment'); sys.argv = ['analyze8.py', RUNS, os.devnull]
from analyze8 import table, units, hit, R, _t, np, inf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

NAME = dict(S1='Shared, 1 variable', S2='Shared, 2 variables', U1='Not shared, 1 variable', U2='Not shared, 2 variables',
            central='Central force', chain='Chain', phase='Phase')
CAPS = (64000, 256000, 1000000)
k = lambda x: f'{x/1000:.1f}'
s = lambda x: f'${x/1000:+.1f}$'
def num(x): return r'$\infty$' if x == inf else f'{x:.1f}' if x < 100 else f'{x:.0f}'

def summary(g, cap, control=1):
    """same computation, seed and order of random draws as the locked analysis"""
    a = table(g, cap); d = a[:, control] - a[:, 2]; n = len(d); h = _t.ppf(.975, n - 1) * d.std(ddof=1) / n**.5
    m = d[IX[g]].mean(1); c = a[:, 0][IX[g]].mean(1); N = np.where(m > 0, c / np.where(m > 0, m, 1), inf)
    lo, hi = np.percentile(N, [2.5, 97.5], method='nearest'); pt = a[:, 0].mean() / d.mean() if d.mean() > 0 else inf
    v = 'pays' if hi <= 36 else 'does not pay' if lo > 36 or d.mean() + h <= 0 else 'undecided'
    return a, d.mean(), d.mean() - h, d.mean() + h, pt, lo, hi, v
rng = np.random.default_rng(8); IX = {}
for g in ('S1', 'S2', 'U1', 'U2', 'chain', 'central', 'phase'): n = len(units(g)); IX[g] = rng.integers(n, size=(20000, n))
def nstar(pt, lo, hi): return (r'none found' if pt == inf else num(pt)) + f' & [{num(lo)}, {num(hi)}]'
def write(f, rows): open(f'{H}/tables/{f}.tex', 'w').write('\n'.join(rows) + '\n')

rows = []
for g in NAME:
    a, d, l, h, pt, lo, hi, v = summary(g, 256000)
    rows.append(f'{NAME[g]} & {k(a[:,0].mean())} & {k(a[:,1].mean())} & {k(a[:,2].mean())} & {s(d)} [{s(l)}, {s(h)}] & {nstar(pt, lo, hi)} & {v} \\\\')
    if g == 'U2': rows.append(r'\midrule')
write('main', rows)

rows = []
for g in NAME:
    for i, cap in enumerate(CAPS):
        a, d, l, h, pt, lo, hi, v = summary(g, cap)
        rows.append(f"{NAME[g] if i == 0 else ''} & {cap:,} & {k(a[:,0].mean())} & {s(d)} [{s(l)}, {s(h)}] & {nstar(pt, lo, hi)} & {v} \\\\")
    if g != 'phase': rows.append(r'\addlinespace')
write('caps', rows)

rows = []
for g in NAME:
    te = [(n, st) for u in units(g) for n, st, _ in u]; f = lambda arm, c: np.mean([hit(R[n, arm, st if arm == 'reuse' else '']) <= c for n, st in te])
    a, d, l, h, pt, lo, hi, v = summary(g, 256000, 3)
    rows.append(f'{NAME[g]} & ' + ' & '.join(f'{100*f(arm, c):.0f}' for c in CAPS[1:] for arm in ('alone', 'reuse', 'rawbest')) + f' & {nstar(pt, lo, hi)} \\\\')
    if g == 'U2': rows.append(r'\midrule')
write('solved', rows)

plt.rcParams.update({'font.size': 10}); INK, GR = '#191919', '#666666'
f, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, q, t in zip(ax, '12', ('One hidden variable per law', 'Two hidden variables per law')):
    for g, c, l, mk in (('S', '#257de0', 'Variables shared across laws', 'o'), ('U', '#f47230', 'Variables not shared', 's')):
        x = table(g + q, 256000); d = np.sort(x[:, 1] - x[:, 2])[::-1] / 1e4
        a.plot(np.arange(1, 25), d, mk, color=c, ms=6.5, mec='white', mew=.8, label=l, zorder=3)
        a.axhline(d.mean(), color=c, lw=1.5, ls=(0, (4, 3)), zorder=2)
    a.axhline(0, color=GR, lw=1); a.set_title(t, loc='left', color=INK, fontsize=11); a.grid(axis='y', color='#e8e8e8', lw=.7); a.set_axisbelow(True)
    a.tick_params(colors=GR, length=0); [p.set_visible(False) for p in a.spines.values()]; a.set_xticks([1, 6, 12, 18, 24]); a.set_xlabel('Block, ordered by saving within each series', color=GR)
ax[0].set_ylabel('Saving per law (10,000 evaluations)', color=GR); ax[0].legend(frameon=False, loc='upper right'); f.tight_layout()
for e in ('pdf', 'png'): f.savefig(f'{ROOT}/figures/fig2_block_savings.{e}', dpi=170)
