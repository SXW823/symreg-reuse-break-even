"""usage: analyze7.py LAWS.json DIR    Factorial experiment. Unit = block (4 matched families, one per cell); value of an arm on a family = mean over its 3 test laws and
the budgets 4k ... 256k (doubling) of [law itself recovered within budget + offset]; offset = C/m for every arm but own (m=3 unless said). Only complete blocks are used."""
import sys,json,pickle,itertools,collections; import numpy as np; from scipy.stats import t as _t
B=json.load(open(sys.argv[1])); D=sys.argv[2]; CELLS=('S1','S2','U1','U2'); GRID=np.array([4000*2**k for k in range(7)]); LOW=np.array([500*2**k for k in range(10)])
R=[json.loads(l) for l in open(D+'/main.jsonl')]; H={(r['sys'],r['arm']):r['hit'] if r['ok'] and r['exact'] else np.inf for r in R}; L={}; BL=[]
for b,*_ in B:
    try:
        x={c:pickle.load(open(f'{D}/lib_{c}b{b}.pkl','rb')) for c in CELLS}
        need=[(f'{c}b{b}_{i}',a) for c in CELLS for i in(3,4,5) for a in(('raw','rawbest','self')+(('own','E2') if x[c]['vars'].get(f'{c}b{b}') else ()))]
        if all(k in H for k in need): BL.append(b); L.update({(c,b):x[c] for c in CELLS})
    except FileNotFoundError: pass
has=lambda c,b:bool(L[c,b]['vars'].get(f'{c}b{b}')); C=lambda c,b:float(L[c,b]['spent'])
def hit(c,b,i,arm): return H[f'{c}b{b}_{i}',arm if arm not in('own','E2') or has(c,b) else 'raw']
def val(arm,c,b,m=3,grid=GRID): off=0 if arm=='own' or m is None else C(c,b)/m; return 100*np.mean([[hit(c,b,i,arm)<=g+off for g in grid] for i in(3,4,5)])
def diff(arm,c,b,**k): return val('own',c,b,**k)-val(arm,c,b,**k)
def flip(d):
    d=np.asarray(d,float); n=len(d); s=np.zeros(1)
    for x in d: s=np.concatenate([s+x,s-x])
    return float((abs(s)>=abs(d.sum())-1e-9).mean())
def two(a,b,N=20000):
    z=np.r_[a,b]; r=np.random.default_rng(0); o=abs(np.mean(a)-np.mean(b)); n=len(a); return (1+sum(abs(q[:n].mean()-q[n:].mean())>=o-1e-9 for q in(r.permutation(z) for _ in range(N))))/(N+1)
def line(nm,d,extra=''): d=np.asarray(d,float); n=len(d); h=_t.ppf(.975,n-1)*d.std(ddof=1)/n**.5; p=flip(d); print(f'  {nm:46s}{d.mean():+6.1f} [{d.mean()-h:+6.1f},{d.mean()+h:+6.1f}] p={p:.4f} blocks +/-/0 {(d>1e-9).sum()}/{(d<-1e-9).sum()}/{(abs(d)<=1e-9).sum()}{extra}'); return p
def P1(**k): return [np.mean([diff('rawbest','S'+j,b,**k)-diff('rawbest','U'+j,b,**k) for j in'12']) for b in BL]
def P2(**k): return [diff('self','S2',b,**k)-diff('self','S1',b,**k) for b in BL]
print(f'{len(BL)} complete blocks of {len(B)}, {4*len(BL)} families, {12*len(BL)} test laws, {len(R)} runs')
print('\nPRIMARY, construction cost shared by the 3 test laws; exact sign flips within blocks')
a=line('1. (own-rawbest): shared minus not shared',P1(),f"  two-sample p={two([diff('rawbest','S'+j,b) for j in'12' for b in BL],[diff('rawbest','U'+j,b) for j in'12' for b in BL]):.4f}")
c=line('2. shared: (own-self): 2 variables minus 1',P2(),f"  two-sample p={two([diff('self','S2',b) for b in BL],[diff('self','S1',b) for b in BL]):.4f}")
h=[min(1,2*min(a,c)),max(a,c)]; h=[max(h[0],0),max(h)]; print('  Holm: smaller p ->',round(h[0],4),', larger p ->',round(h[1],4),'(test',1 if a<=c else 2,'is the smaller)')
print('\nDECLARED SECONDARY: the same two contrasts with the construction cost ignored'); line('1. cost ignored',P1(m=None)); line('2. cost ignored',P2(m=None))
print('\nBY CELL: own minus control, cost/3 | cost ignored')
for q in CELLS:
    for arm in('raw','rawbest','E2','self'): line(f'{q} own vs {arm} + C/3',[diff(arm,q,b) for b in BL])
    for arm in('raw','rawbest','E2','self'): line(f'{q} own vs {arm}, cost ignored',[diff(arm,q,b,m=None) for b in BL])
print('\nHOW MANY LAWS MUST SHARE THE COST: own minus control + C/m')
for q in('S1','S2'):
    for arm in('rawbest','self'): print(f'  {q} vs {arm:8s}',' '.join(f"m={m if m else 'inf'}: {np.mean([diff(arm,q,b,m=m) for b in BL]):+.1f}" for m in(3,6,12,24,48,96,None)))
print('\nCONSTRUCTION'); 
for q in CELLS: print(f"  {q} families with a variable {sum(has(q,b) for b in BL)}/{len(BL)}, training laws solved {np.mean([len(L[q,b]['solved']) for b in BL]):.1f}/3, cost mean {np.mean([C(q,b) for b in BL]):.0f} median {np.median([C(q,b) for b in BL]):.0f}")
print('\nSUCCESS BY TARGET BUDGET (no cost added)\n  '+' '*12+''.join(f'{g/1000:7g}k' for g in LOW))
for q in CELLS:
    for arm in('raw','rawbest','E2','self','own'): print(f'  {q} {arm:9s}'+''.join(f'{np.mean([hit(q,b,i,arm)<=g for b in BL for i in(3,4,5)]):8.2f}' for g in LOW))
print('\nself: how solved',{q:dict(collections.Counter(r['how']+(' yes' if r['exact'] and r['ok'] else ' no') for r in R if r['arm']=='self' and r['fam'][:2]==q)) for q in CELLS}); print('median evaluations of self when solved',{q:int(np.median([r['hit'] for r in R if r['arm']=='self' and r['fam'][:2]==q and r['exact']] or [0])) for q in CELLS}); print('median evaluations of own (families with a variable) when solved',{q:int(np.median([r['hit'] for r in R if r['arm']=='own' and r['fam'][:2]==q and r['exact']] or [0])) for q in CELLS}); print('accurate but not the law itself',sum(r['ok'] and not r['exact'] for r in R),'of',sum(r['ok'] for r in R))
