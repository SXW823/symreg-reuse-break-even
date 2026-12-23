"""usage: analyze.py LIBS.pkl RUNS.jsonl [more.jsonl ...]"""
from s4lib import *; import itertools
GRID=[4000,8000,16000,32000,64000]; FULL=[1000*2**k for k in range(8)]; M=24
L=pickle.load(open(sys.argv[1],'rb'))['all']; R=[r for f in sys.argv[2:] for r in map(json.loads,open(f))]
C=np.array([b['spent'] for b in L],float); SEEDS=(100,101,102,103,104)
T={}   # (sys,arm) -> list of (seed index, evaluations to verified recovery or inf)
for r in R: T.setdefault((r['sys'],r['arm']),{})[SEEDS.index(r['seed'])]=(r['hit'] if r['ok'] else np.inf)
S=sorted({k[0] for k in T},key=lambda n:(SY[n].family,n)); fam={n:SY[n].family for n in S}
def times(n,arm):
    """array over runs of (library index, time); an arm without variables is the plain raw search"""
    if arm=='E2':
        a=[(i,t) for k in range(5) for i,t in T.get((n,f'E2_{k}'),{}).items()]
        have={i for i,_ in a}; return a+[(i,t) for i,t in T[n,'raw'].items() if i not in have for _ in range(5)]
    d=T.get((n,arm),{}); return [(i,d.get(i,T[n,'raw'][i] if arm!='hand' else np.inf)) for i in range(5)]
def curve(n,arm,grid,off=None):
    """success rate at total budget b + off[library]"""
    t=times(n,arm); return np.array([np.mean([x<=b+(0 if off is None else off[i]) for i,x in t]) for b in grid])
def perm(d,B=20000):
    d=np.asarray(d); r=np.random.default_rng(0); s=r.choice([-1,1],(B,len(d))); return (1+(abs((s*d).mean(1))>=abs(d.mean())-1e-12).sum())/(B+1)
def boot(d): r=np.random.default_rng(1); d=np.asarray(d); return np.percentile(d[r.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5])
def comp(name,a,b,sel=None):
    d=np.array([a[n]-b[n] for n in S if sel is None or sel(n)]); lo,hi=boot(d); print(f"  {name:58s} diff {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={perm(d):.4f} better/worse/tie {(d>0).sum()}/{(d<0).sum()}/{(d==0).sum()}"); return d
print('library costs',C.astype(int),'mean',int(C.mean())); own=L and {n:curve(n,'own',GRID).mean() for n in S}
A={('raw','0'):{n:curve(n,'raw',GRID).mean() for n in S},('raw','M'):{n:curve(n,'raw',GRID,C/M).mean() for n in S},('raw','all'):{n:curve(n,'raw',GRID,C).mean() for n in S},
   ('E2','0'):{n:curve(n,'E2',GRID).mean() for n in S},('E2','M'):{n:curve(n,'E2',GRID,C/M).mean() for n in S},('hand','0'):{n:curve(n,'hand',GRID).mean() for n in S}}
print('PRIMARY (all 24 systems, equal total budget, training cost shared by 24 systems)')
comp('own vs raw + training share',own,A['raw','M']); comp('own vs E2 + training share',own,A['E2','M'])
A['warm','0']={n:curve(n,'warm',GRID).mean() for n in S}; A['short','M']={n:curve(n,'short',GRID,C/M).mean() for n in S}; A['short','0']={n:curve(n,'short',GRID).mean() for n in S}; A['rawbest','M']={n:curve(n,'rawbest',GRID,C/M).mean() for n in S}
comp('own vs warm start (same training cost)',own,A['warm','0'])
print('SECONDARY'); comp('own vs short pairs + training share',own,A['short','M']); comp('own vs short pairs, training free',own,A['short','0']); comp('own vs best-tuned raw + training share',own,A['rawbest','M']); comp('warm vs raw + training share',A['warm','0'],A['raw','M'])
for f in ('chain','central','phase'):
    for nm,ref in (('raw',A['raw','M']),('E2',A['E2','M']),('warm',A['warm','0'])): comp(f'leave out {f}: own vs {nm}',own,ref,lambda n:fam[n]!=f)
has={(f,i) for i,b in enumerate(L) for f in b['vars'] if b['vars'][f]}; print('  libraries with a variable per family',{f:sum((f,i) in has for i in range(5)) for f in ('chain','central','phase')}); comp('own vs raw, whole training cost given to each system',own,A['raw','all']); comp('own vs raw, training free',own,A['raw','0']); comp('own vs E2, training free',own,A['E2','0']); comp('own vs hand-designed',own,A['hand','0']); comp('E2 vs raw',A['E2','0'],A['raw','0'])
for f in ('chain','central','phase'): comp(f'{f}: own vs raw + share',own,A['raw','M'],lambda n:fam[n]==f); comp(f'{f}: own vs E2 + share',own,A['E2','M'],lambda n:fam[n]==f); comp(f'{f}: own vs warm',own,A['warm','0'],lambda n:fam[n]==f); comp(f'{f}: own vs short + share',own,A['short','M'],lambda n:fam[n]==f)
if any(k[1]=='cross' for k in T):
    cr={n:curve(n,'cross',GRID).mean() for n in S}; comp('cross-family vs raw, training free',cr,A['raw','0']); comp('cross-family vs own',cr,own)
    for f in ('chain','central','phase'): comp(f'{f}: cross-family vs raw',cr,A['raw','0'],lambda n:fam[n]==f)
if any(k[1]=='own_deep' for k in T):
    dp={n:curve(n,'own_deep',GRID).mean() for n in S}; comp('deep-training library vs raw, training free',dp,A['raw','0'])
    for f in ('chain','central','phase'): comp(f'{f}: deep vs raw, whole deep... (free)',dp,A['raw','0'],lambda n:fam[n]==f)
print('\nmean success by budget'); print('budget'.ljust(16),*[f'{b//1000:>5d}k' for b in FULL])
for arm in ('raw','rawbest','own','warm','short','E2','hand','cross','own_deep'):
    if arm in('cross','own_deep') and not any(k[1]==arm for k in T): continue
    for f in ('all','chain','central','phase'): print(f'{arm:9s}{f:7s}',*[f'{x:6.2f}' for x in np.mean([curve(n,arm,FULL) for n in S if f in('all',fam[n])],0)])
print('\nper system: median evaluations to recovery (inf = fewer than half recovered)')
med=lambda n,a:np.median([t for _,t in times(n,a)]); print(f"{'':14s}{'raw(2M)':>9s}{'rawbest':>9s}{'own':>9s}{'warm':>9s}{'short':>9s}{'E2':>9s}{'hand':>9s}")
for n in S: print(f'{n:14s}'+''.join(f'{med(n,a):9.0f}' for a in ('raw','rawbest','own','warm','short','E2','hand')))
# break-even: number of target systems after which training has paid for itself, evaluations capped at 200k per system
cap=lambda n,a,c=200000:np.mean([min(t,c) for _,t in times(n,a)])
for f in ('all','chain','phase','central'):
    X=[n for n in S if f in('all',fam[n])]; sv=np.mean([cap(n,'raw')-cap(n,'own') for n in X]); c=C.mean() if f=='all' else np.mean([b['fam_spent'][f] for b in L]); print(f'break-even {f}: saved per system {sv:.0f}, training {c:.0f} -> {c/sv if sv>0 else float("inf"):.1f} systems')
print('runs',len(R),'hits failing the wide check',sum(r['hit']>0 and not r['ok'] for r in R),'invalid share by arm',{a:round(float(np.mean([r['bad'] for r in R if r['arm'].startswith(a)])),3) for a in ('raw','own','warm','short','E2_','hand')},'evals per cpu-second',{a:int(sum(r['evals'] for r in R if r['arm'].startswith(a))/sum(r['cpu'] for r in R if r['arm'].startswith(a))) for a in ('raw','own','warm','short','E2_','hand')})
