"""usage: analyze5.py DIR main|sec   Each law is a test law in 6 of the 10 splits; its value is the mean over those instances. Primary unit = family
(mean of its laws, exact two-sided sign-flip test over the 8 families, t interval with 7 degrees of freedom); laws as units = sensitivity analysis.
Value of an arm on an instance = mean over budgets b (4k ... 256k, doubling) of [law recovered within b + offset evaluations]."""
from fam5 import *
import itertools; from scipy.stats import t as _t; tq=_t.ppf
D,part=sys.argv[1],sys.argv[2]; GRID=np.array([4000*2**k for k in range(7)]); LOW=np.array([500*2**k for k in range(10)]); FULL=LOW
M0=3            # laws of one family that share the family's construction cost: the 3 laws really tested in each split (primary); 12 = conditional reading
Q=[q for q in json.load(open(D+'/plan.json')) if q['main']==(part=='main')]
R=[json.loads(l) for l in open(f'{D}/{part}.jsonl')]; T={}
for r in R: T.setdefault((r['sys'],r['split']),{})[r['arm']]=r['hit'] if r['ok'] else np.inf
LIB={(q['fam'],q['split']):pickle.load(open(f"{D}/lib_{q['fam']}_{q['split']}.pkl",'rb')) for q in Q}
I=[(q['fam'],n,q['split']) for q in Q for n in q['test']]; FAMS=list(dict.fromkeys(f for f,_,_ in I)); LAWS=sorted({(f,n) for f,n,_ in I})
C={k:float(b['spent']) for k,b in LIB.items()}
STRUCT={}       # laws whose equations have the same set of terms (only coefficients differ)
if not os.environ.get('DEV5'):
    for f in FAM:
        for nm,_,ts in FAM[f]: STRUCT[nm]=frozenset(show(t) for t in ts)
twin={(n,q['split']):any(n in STRUCT and STRUCT[n]==STRUCT.get(m) for m in q['train']) for q in Q for n in q['test']}
def times(i,arm):
    """evaluations to verified recovery; an arm that needs variables or solved equations which the builder did not deliver falls back to the plain raw search"""
    f,n,sp=i; t=T[n,sp]; b=LIB[f,sp]
    has=bool(b['vars'].get(f)) if arm in ('own','E2o') else any(x[0]!='c' and size(x)<=14 for ts in b['solved_raw'].values() for x in ts) if arm=='warm' else True
    if not has: return [t['raw']]
    return [t[f'{arm}_{k}'] for k in range(3)] if arm in ('E2x','E2o') else [t[arm]]     # a missing run raises an error, it never counts as a fallback
def value(arm,M=None,grid=GRID,sel=None):
    """law -> value; M: construction cost of the split's library / M is added to the budget of this arm"""
    out={}
    for i in I:
        if sel and not sel(i): continue
        o=C[i[0],i[2]]/M if M else 0.; out.setdefault(i[:2],[]).append(np.mean([[x<=b+o for x in times(i,arm)] for b in grid]))
    return {k:float(np.mean(v)) for k,v in out.items()}
def perm(d,B=100000):
    s=np.random.default_rng(0).choice([-1,1],(B,len(d))); return (1+(abs((s*d).mean(1))>=abs(d.mean())-1e-12).sum())/(B+1)
def boot(d): return np.percentile(d[np.random.default_rng(1).integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5])
def comp(name,a,b,fams=None,quiet=False):
    """p, interval and verdict at family level; the law-level version is printed next to it"""
    K=[k for k in a if fams is None or k[0] in fams]; d=np.array([a[k]-b[k] for k in K]); F=sorted({k[0] for k in K}); g=np.array([d[[k[0]==f for k in K]].mean() for f in F]); m=g.mean(); n=len(g)
    pf=float(np.mean([abs((np.array(s)*g).mean())>=abs(m)-1e-12 for s in itertools.product([-1,1],repeat=n)])); h=tq(.975,n-1)*g.std(ddof=1)/n**.5 if n>1 else 9.; lo,hi=m-h,m+h; pl=perm(d); l2,h2=boot(d); loo=[np.delete(g,i).mean() for i in range(n)] if n>1 else [m]
    if not quiet: print(f"  {name:32s} {100*m:+6.1f} [{100*lo:+6.1f},{100*hi:+6.1f}] p={pf:.4f} families +/-/0 {(g>1e-9).sum()}/{(g<-1e-9).sum()}/{(abs(g)<=1e-9).sum()} leave-one-out {100*min(loo):+.1f}..{100*max(loo):+.1f} | laws: {100*d.mean():+.1f} [{100*l2:+.1f},{100*h2:+.1f}] p={pl:.4f} {(d>1e-9).sum()}/{(d<-1e-9).sum()}/{(abs(d)<=1e-9).sum()}")
    return dict(p=pf if m>0 else 1.,pl=pl if d.mean()>0 else 1.,d=m,lo=lo,hi=hi)
def verdict(x): return 'effect small (95% CI within +-5 points)' if x['lo']>-.05 and x['hi']<.05 else 'better' if x['p']<.05 else 'WORSE' if x['hi']<0 else 'inconclusive'
print(f'{len(LAWS)} laws, {len(I)} instances, {len(R)} runs')
print('\nCONSTRUCTION per family: cost mean [min,max], splits with a variable, variables')
for f in FAMS:
    L=[LIB[k] for k in LIB if k[0]==f]; c=[b['spent'] for b in L]; vs={}
    for b in L:
        for e in b['vars'].get(f,[]): vs[show(e)]=vs.get(show(e),0)+1
    print(f"  {f:13s}{np.mean(c):9.0f} [{min(c)},{max(c)}] {sum(bool(b['vars'].get(f)) for b in L)}/{len(L)} solved {np.mean([len(b['solved']) for b in L]):.1f}/2 ",dict(sorted(vs.items(),key=lambda t:-t[1])[:8]))
own=value('own'); cross=value('cross')
def Q1(sel=None,grid=GRID,fams=None):
    x=value('cross',None,grid,sel); return [comp('cross vs '+a,x,value(a,None,grid,sel),fams) for a in ('raw','rawbest','E2x')]
def Q2(M=M0,sel=None,grid=GRID,fams=None,arms=('raw','rawbest','E2o','warm','short','screen')):
    x=value('own',None,grid,sel); return [comp(f"own vs {a}"+('' if a=='warm' else f' + cost/{M}' if M else ' (cost ignored)'),x,value(a,None if a=='warm' else M,grid,sel),fams) for a in arms]
print('\nPRIMARY  (budgets 4k-256k)\n Q1 frozen stage-4 variables on new families, their cost not charged'); a=Q1(); print('   ',[verdict(x) for x in a]); print(f' Q2 frozen construction procedure, cost shared by {M0} laws'); b=Q2(); print('   ',[verdict(x) for x in b])
print(' Q2 again with the cost shared by 12 laws (conditional reading)'); b12=Q2(12)
def gate(k,b,lab):
    p1=max(x[k] for x in a); p2=max(x[k] for x in b[:3]); p2b=max(x[k] for x in b[3:]); lo,hi=min(p1,p2),max(p1,p2); h=lambda p:min(1,2*lo) if p==lo else max(min(1,2*lo),hi)
    print(f"  [{lab}] Q1 p {p1:.4f} Holm {h(p1):.4f} {'PASS' if h(p1)<.05 else 'not passed'} | Q2a p {p2:.4f} Holm {h(p2):.4f} {'PASS' if h(p2)<.05 else 'not passed'} | Q2b (read only if Q2a passes) p {p2b:.4f} {'PASS' if h(p2)<.05 and p2b<.05 else 'not passed'}")
print(' DECISION (p = largest of the comparisons)'); gate('p',b,'PRIMARY: families, cost/3'); gate('p',b12,'conditional: families, cost/12'); gate('pl',b,'sensitivity: laws, cost/3'); gate('pl',b12,'sensitivity: laws, cost/12')
print('\nSECONDARY\n Q1 against further controls'); [comp('cross vs '+x,cross,value(x)) for x in ('short','hand')]; comp('E2x vs raw',value('E2x'),value('raw'))
print(' Q1 with the stage-4 library cost shared by 40 laws')
o=np.mean([b['spent'] for b in pickle.load(open(H5+'/s4/results/libs2.pkl','rb'))['all']])/40; x={}
for i in I: x.setdefault(i[:2],[]).append(np.mean([T[i[1],i[2]]['rawbest']<=b+o for b in GRID]))
comp('cross vs rawbest + cost/40',cross,{k:float(np.mean(v)) for k,v in x.items()})
print(' Q2, cost ignored'); Q2(None)
print(' Q2, whole cost to one law'); comp('own vs rawbest + cost',own,value('rawbest',1)); comp('own vs hand-designed',own,value('hand')); comp('own vs cross',own,cross); comp('E2o vs raw',value('E2o'),value('raw')); comp('rawbest vs raw',value('rawbest'),value('raw'))
print(' low budgets included (0.5k-256k)'); Q1(grid=LOW); Q2(grid=LOW)
if any(twin.values()): print(' without instances where a training law has the same terms as the test law'); s=lambda i:not twin[i[1],i[2]]; Q2(sel=s)
print(' only splits where a variable was built'); s=lambda i:bool(LIB[i[0],i[2]]['vars'].get(i[0])); Q2(sel=s) if any(map(s,I)) else None
print('\nBY FAMILY (difference in points; own arms: cost/3)')
print('  '+'family'.ljust(13)+''.join(x.rjust(11) for x in ('x-raw','x-rawbest','x-E2x','o-raw','o-rawbest','o-E2o','o-warm','o-short','o-screen')))
V={a:value(a) for a in ('raw','rawbest','E2x','warm')}; W={a:value(a,M0) for a in ('raw','rawbest','E2o','short','screen')}
for f in FAMS:
    m=lambda d:100*np.mean([v for k,v in d.items() if k[0]==f]); print('  '+f.ljust(13)+''.join(f'{z:11.1f}' for z in [m(cross)-m(V[a]) for a in ('raw','rawbest','E2x')]+[m(own)-m(W[a]) for a in ('raw','rawbest','E2o')]+[m(own)-m(V['warm'])]+[m(own)-m(W[a]) for a in ('short','screen')]))
if os.path.exists(H5+'/reach5.json') and not os.environ.get('DEV5') and part=='main':
    RE=json.load(open(H5+'/reach5.json'))['law']; print('\nBY REACHABILITY (fixed before any search; law-level means, cost/3)')
    for lab,g in (('shared sub-expression exists',[k for k in LAWS if RE[k[1]]['S'] or RE[k[1]]['E']]),('none exists',[k for k in LAWS if not(RE[k[1]]['S'] or RE[k[1]]['E'])])): print(f'  {lab:30s} {len(g):2d} laws',' '.join(f"own-{a}: {100*np.mean([own[k]-W[a][k] for k in g]):+.1f}" for a in W),f"own-warm: {100*np.mean([own[k]-V['warm'][k] for k in g]):+.1f}")
print('\nMEAN SUCCESS BY BUDGET (target-law budget only)\n  '+'arm'.ljust(9)+''.join(f'{b/1000:7g}k' for b in FULL))
for arm in ('raw','rawbest','cross','E2x','own','warm','E2o','short','screen','hand'): print('  '+arm.ljust(9)+''.join(f'{np.mean([np.mean([x<=b for x in times(i,arm)]) for i in I]):8.2f}' for b in FULL))
print('\nMEAN SUCCESS PER LAW (value, 4k-256k)\n  '+'law'.ljust(14)+''.join(a.rjust(8) for a in ('raw','rawbest','cross','own','warm','short','screen','hand')))
A={a:value(a) for a in ('raw','rawbest','cross','own','warm','short','screen','hand')}
for k in LAWS: print('  '+k[1].ljust(14)+''.join(f'{A[a][k]:8.2f}' for a in A))
print('\nBREAK-EVEN: laws needed before construction has paid for itself (evaluations capped at 256k per law)')
cap=lambda i,a:np.mean([min(x,256000) for x in times(i,a)])
for f in ['all']+FAMS:
    J=[i for i in I if f in ('all',i[0])]; c=np.mean([C[i[0],i[2]] for i in J]); print('  '+f.ljust(13),'cost',int(c),' '.join(f"vs {a}: saves {s:.0f}/law -> {c/s if s>0 else np.inf:.1f} laws;" for a in ('raw','rawbest') for s in [np.mean([cap(i,a)-cap(i,'own') for i in J])]))
G={}
for r in R: G.setdefault(r['arm'].split('_')[0],[]).append(r)
print('\nCHECKS'); print('  found but failing the wide check:',{a:sum(r['hit']>0 and not r['ok'] for r in v) for a,v in G.items()}); print('  microseconds per evaluation:',{a:round(1e6*sum(r['cpu'] for r in v)/sum(r['evals'] for r in v),1) for a,v in G.items()}); print('  invalid / duplicate share:',{a:(round(float(np.mean([r['bad'] for r in v])),2),round(float(np.mean([r['dup'] for r in v])),2)) for a,v in G.items()}); print('  screen cost',{f:int(np.mean([r['screen_cost'] for r in G['screen'] if r['fam']==f])) for f in FAMS})
