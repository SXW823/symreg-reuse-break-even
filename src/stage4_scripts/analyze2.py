"""usage: analyze2.py LIBS.pkl RUNS.jsonl [more.jsonl ...]"""
from s4lib import *
for nm,fam_,_ in json.load(open(H+'/laws_round2.json')): SY[nm]=type('S',(),{'family':fam_})(); import itertools
OLDGRID=[4000,8000,16000,32000,64000]; GRID=OLDGRID+[128000,256000]; FULL=[1000*2**k for k in range(9)]; M=36
L=pickle.load(open(sys.argv[1],'rb'))['all']; R=[r for f in sys.argv[2:] for r in map(json.loads,open(f))]
C=np.array([b['spent'] for b in L],float); SEEDS=(500,501,502,503,504)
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
print('library costs',C.astype(int),'mean',int(C.mean()),'| libraries with a variable',{f:sum(bool(b['vars'].get(f)) for b in L) for f in ('chain','central','phase')})
H_=[('H1 own vs best-tuned raw + share','rawbest',C/M),('H2 own vs E2 + share','E2',C/M),('H3 own vs warm start','warm',None),('H4 own vs short pairs + share','short',C/M),('H5 own vs per-law screening + share','screen',C/M)]
def val(arm,off=None,grid=GRID): return {n:curve(n,arm,grid,off).mean() for n in S}
for g,nm in ((GRID,'PRIMARY 4k-256k'),(OLDGRID,'SECONDARY: round-1 metric 4k-64k')):
    print(nm); own=val('own',None,g); P=[]
    for t,a,off in H_: P.append(perm(comp(t,own,val(a,off,g))))
    o=np.argsort(P); hol=np.empty(5); m=0
    for r_,k in enumerate(o): m=max(m,min(1,(5-r_)*P[k])); hol[k]=m
    print('   Holm-adjusted p',dict(zip(('H1','H2','H3','H4','H5'),hol.round(4).tolist())))
own=val('own'); print('SECONDARY')
for t,a,off in H_:
    for f in ('chain','central','phase'): comp(f'{f}: {t}',own,val(a,off),lambda n:fam[n]==f)
    for f in ('chain','central','phase'): comp(f'leave out {f}: {t}',own,val(a,off),lambda n:fam[n]!=f)
comp('own vs raw (default config) + share',own,val('raw',C/M)); comp('own vs best-tuned raw, whole cost to each system',own,val('rawbest',C)); comp('own vs best-tuned raw, training free',own,val('rawbest')); comp('own vs hand-designed',own,val('hand')); comp('E2 vs raw',val('E2'),val('raw')); comp('warm vs best-tuned raw + share',val('warm'),val('rawbest',C/M)); comp('ownwarm vs own',val('ownwarm'),own); comp('ownwarm vs warm',val('ownwarm'),val('warm'))
print('\nmean success by budget'); print('budget'.ljust(16),*[f'{b//1000:>5d}k' for b in FULL])
for arm in ('raw','rawbest','own','warm','ownwarm','short','screen','E2','hand'):
    pass
    for f in ('all','chain','central','phase'): print(f'{arm:9s}{f:7s}',*[f'{x:6.2f}' for x in np.mean([curve(n,arm,FULL) for n in S if f in('all',fam[n])],0)])
print('\nper system: median evaluations to recovery (inf = fewer than half recovered)')
med=lambda n,a:np.median([t for _,t in times(n,a)]); print(f"{'':14s}{'raw':>9s}{'rawbest':>9s}{'own':>9s}{'warm':>9s}{'short':>9s}{'E2':>9s}{'hand':>9s}")
for n in S: print(f'{n:14s}'+''.join(f'{med(n,a):9.0f}' for a in ('raw','rawbest','own','warm','short','E2','hand')))
# break-even: number of target systems after which training has paid for itself, evaluations capped at 200k per system
cap=lambda n,a,c=256000:np.mean([min(t,c) for _,t in times(n,a)])
for f in ('all','chain','phase','central'):
    X=[n for n in S if f in('all',fam[n])]; sv=np.mean([cap(n,'rawbest')-cap(n,'own') for n in X]); c=C.mean() if f=='all' else np.mean([b['fam_spent'][f] for b in L]); print(f'break-even {f}: saved per system {sv:.0f}, training {c:.0f} -> {c/sv if sv>0 else float("inf"):.1f} systems')
sc=[r for r in R if r['arm']=='screen']; print('screen control:',{f:(int(np.mean([r['screen_cost'] for r in sc if fam[r['sys']]==f])),float(np.mean([r['accepted'] for r in sc if fam[r['sys']]==f]))) for f in ('chain','central','phase')},'(mean cost, share accepted)'); print('runs',len(R),'hits failing the wide check',sum(r['hit']>0 and not r['ok'] for r in R),'invalid share by arm',{a:round(float(np.mean([r['bad'] for r in R if r['arm'].startswith(a)])),3) for a in ('raw','own','warm','short','E2_','hand')},'evals per cpu-second',{a:int(sum(r['evals'] for r in R if r['arm'].startswith(a))/sum(r['cpu'] for r in R if r['arm'].startswith(a))) for a in ('raw','own','warm','short','E2_','hand')})
