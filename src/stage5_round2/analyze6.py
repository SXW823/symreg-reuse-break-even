"""usage: analyze6.py DIR    Round 2. Unit = family (mean over its laws, each law the mean over its test instances); exact two-sided sign-flip test,
t interval; laws as units = sensitivity. Value of an arm = mean over budgets 4k ... 256k (doubling) of [recovered within b + offset].
Only complete permutations are used (all planned runs of the permutation present)."""
import os,sys; sys.argv=[sys.argv[0]]+sys.argv[1:]; from run6 import *
import itertools; from scipy.stats import t as _t
D=sys.argv[1]; GRID=np.array([4000*2**k for k in range(7)]); LOW=np.array([500*2**k for k in range(10)])
R=[json.loads(l) for l in open(D+'/main.jsonl')]; T={}
for r in R: T.setdefault((r['sys'],r['split']),{})[r['arm']]=r['hit'] if r['ok'] else np.inf
Q=json.load(open(D+'/plan.json')); full=[p for p in sorted({q['perm'] for q in Q}) if all(j[3] in T.get((j[2],j[0]),{}) for q in Q if q['perm']==p for j in jobs(q,D))]; Q=[q for q in Q if q['perm'] in full]; assert Q,'no complete permutation yet'
LIB={(q['fam'],q['split']):pickle.load(open(path(q,D),'rb')) for q in Q}; NT={(q['fam'],q['split']):len(q['test']) for q in Q}
I=[(q['fam'],n,q['split']) for q in Q for n in q['test']]; FAMS=list(dict.fromkeys(i[0] for i in I)); LAWS=sorted({i[:2] for i in I})
def times(i,arm):
    f,n,sp=i; t=T[n,sp]; b=LIB[f,sp]
    if arm in('own2','E2'): has=bool(b['new']['vars'])
    elif arm=='warm2': has=any(x[0]!='c' and size(x)<=14 for ts in b['new']['solved'].values() for x in ts)
    elif arm=='own1': has=bool(b['old']['vars'].get(f))
    else: has=True
    if not has: return [t['raw']]
    return [t[f'E2_{k}'] for k in range(KE2)] if arm=='E2' else [t[arm]]
def value(arm,off='new',share=None,grid=GRID,sel=None):
    """off: whose construction cost is added to this arm's budget (new, old or None); shared by the laws really tested in the split unless share is given"""
    o={}
    for i in I:
        if sel and not sel(i): continue
        c=LIB[i[0],i[2]][off]['spent']/(share or NT[i[0],i[2]]) if off else 0.; o.setdefault(i[:2],[]).append(np.mean([[x<=b+c for x in times(i,arm)] for b in grid]))
    return {k:float(np.mean(v)) for k,v in o.items()}
def perm(d,B=100000): s=np.random.default_rng(0).choice([-1,1],(B,len(d))); return (1+(abs((s*d).mean(1))>=abs(d.mean())-1e-12).sum())/(B+1)
def comp(name,a,b):
    K=list(a); d=np.array([a[k]-b[k] for k in K]); F=sorted({k[0] for k in K}); g=np.array([d[[k[0]==f for k in K]].mean() for f in F]); n=len(g); m=g.mean(); S=np.array(list(itertools.product([-1,1],repeat=n))); p=float((abs(S@g/n)>=abs(m)-1e-12).mean()); h=_t.ppf(.975,n-1)*g.std(ddof=1)/n**.5; loo=[np.delete(g,i).mean() for i in range(n)]
    print(f"  {name:30s} {100*m:+6.1f} [{100*(m-h):+6.1f},{100*(m+h):+6.1f}] p={p:.4f} families +/-/0 {(g>1e-9).sum()}/{(g<-1e-9).sum()}/{(abs(g)<=1e-9).sum()} leave-one-out {100*min(loo):+.1f}..{100*max(loo):+.1f} | laws {100*d.mean():+.1f} p={perm(d):.4f} {(d>1e-9).sum()}/{(d<-1e-9).sum()}/{(abs(d)<=1e-9).sum()}")
    return p if m>0 else 1.
print(f'complete permutations {full}; {len(FAMS)} families, {len(LAWS)} laws, {len(I)} instances, {len(R)} runs')
print('\nCONSTRUCTION: cost, splits with a variable, laws solved per split')
for f in FAMS:
    L=[LIB[k] for k in LIB if k[0]==f]; vs={}
    for b in L:
        for e in b['new']['vars']: vs[show(e)]=vs.get(show(e),0)+1
    print(f"  {f:14s} new {np.mean([b['new']['spent'] for b in L]):8.0f} {sum(bool(b['new']['vars']) for b in L)}/{len(L)} {np.mean([len(b['new']['solved']) for b in L]):.1f}/2 | old {np.mean([b['old']['spent'] for b in L]):8.0f} {sum(bool(b['old']['vars'].get(f)) for b in L)}/{len(L)} {np.mean([len(b['old']['solved']) for b in L]):.1f}/2 |",dict(sorted(vs.items(),key=lambda t:-t[1])[:6]))
MAIN=('raw','rawbest','E2'); GATE=('warm2','short','self'); W=lambda a,**k:value(a,None if a=='warm2' else 'new',**k)
print('\nPRIMARY: new construction, cost shared by the laws really tested in each split'); own=value('own2',None); p1=max([comp('own2 vs '+a,own,W(a)) for a in MAIN]); print(' second step (a claim needs the primary test to pass; differences are always reported)'); p2=max([comp('own2 vs '+a,own,W(a)) for a in GATE])
print(f"  DECISION primary p = {p1:.4f} {'PASS' if p1<.05 else 'not passed'}{' (also below .025, i.e. robust to having had two rounds)' if p1<.025 else ''} | gated p = {p2:.4f} {'PASS' if p1<.05 and p2<.05 else 'not passed'}")
print('\nSECONDARY\n old (round 1) construction on the same families'); o1=value('own1',None); [comp('own1 vs '+a,o1,value(a,'old')) for a in ('raw','rawbest')]; comp('own2 vs own1, costs ignored',own,o1)
print(' cost of the new construction ignored'); [comp('own2 vs '+a,own,value(a,None)) for a in MAIN+GATE]
print(' cost shared by 12 laws / borne by one law'); comp('own2 vs rawbest + cost/12',own,value('rawbest',share=12)); comp('own2 vs rawbest + cost',own,value('rawbest',share=1))
print(' budgets 0.5k-256k'); x=value('own2',None,grid=LOW); [comp('own2 vs '+a,x,W(a,grid=LOW)) for a in MAIN+GATE]
print(' other arms'); comp('self vs rawbest',value('self',None),value('rawbest',None)); comp('warm2 vs rawbest + cost',value('warm2',None),value('rawbest')); comp('E2 vs raw',value('E2',None),value('raw',None))
print('\nBY FAMILY (points)\n  '+'family'.ljust(14)+''.join(a.rjust(9) for a in MAIN+GATE+('own1',)))
A={a:W(a) for a in MAIN+GATE}; A['own1']=o1
for f in FAMS: m=lambda d:100*np.mean([v for k,v in d.items() if k[0]==f]); print('  '+f.ljust(14)+''.join(f'{m(own)-m(A[a]):+9.1f}' for a in A))
print('\nMEAN SUCCESS BY BUDGET (target-law budget only)\n  '+'arm'.ljust(9)+''.join(f'{b/1000:7g}k' for b in LOW))
for a in ('raw','rawbest','own2','own1','warm2','E2','short','self'): print('  '+a.ljust(9)+''.join(f'{np.mean([np.mean([x<=b for x in times(i,a)]) for i in I]):8.2f}' for b in LOW))
print('\nPER LAW (4k-256k)\n  '+'law'.ljust(16)+''.join(a.rjust(8) for a in ('raw','rawbest','own2','own1','warm2','short','self'))); A={a:value(a,None) for a in ('raw','rawbest','own2','own1','warm2','short','self')}
for k in LAWS: print('  '+k[1].ljust(16)+''.join(f'{A[a][k]:8.2f}' for a in A))
G={}
for r in R: G.setdefault(r['arm'].split('_')[0],[]).append(r)
print('\nfound but failing the wide check:',{a:sum(r['hit']>0 and not r['ok'] for r in v) for a,v in G.items()},'\nmicroseconds per evaluation:',{a:round(1e6*sum(r['cpu'] for r in v)/sum(r['evals'] for r in v),1) for a,v in G.items()},'\nself: solved by the solver alone',f"{sum(r.get('solver',False) for r in G['self'])}/{len(G['self'])}")
