"""usage: analyze8.py DIR OUT.json    Fair-solver experiment. Written and locked before the laws were drawn.
Cost of a run = evaluations until the law itself is recovered, truncated at CAP (failures and approximations = CAP, never less than what step 1 spent).
C_b = the three training laws by S* alone at the same cap. Unit: block (factorial cells), law (stage-4 types; library cost averaged over the 5 training sets)."""
import sys,json,collections,numpy as np; from scipy.stats import t as _t
D,OUT=sys.argv[1:3]; R={(r['sys'],r['arm'],r['set']):r for r in map(json.loads,open(D+'/runs.jsonl'))}; fac=json.load(open(D+'/fac.json')); NB=len(fac); BL=[b[0] for b in fac]; s4=collections.defaultdict(list); [s4[f].append(n) for n,f,_ in json.load(open(D+'/s4.json'))]
inf=np.inf; CAPS=(64000,256000,1000000); GRID=np.array([4000*2**k for k in range(7)]); hit=lambda r:r['hit'] if r['ok'] and r['exact'] else inf
def cost(r,cap): return max(min(hit(r),cap),min(r['fcost'],cap))
def cb(tr,cap): return sum(max(min(hit(R[n,'alone','']),cap),R[n,'alone','']['fcost']) for n in tr)   # the library needs step 1 in full, also when it costs more than the cap
def units(g):
    """per unit: list of (test law, training set, training laws)"""
    if g in('S1','S2','U1','U2'): return [[(f'{g}b{b}_{i}',f'{g}b{b}',[f'{g}b{b}_{j}' for j in range(3)]) for i in(3,4,5)] for b in BL]
    L=s4[g]; return [[(n,f'{g}{k}',L[3*k:3*k+3]) for k in range(5)] for n in L[15:]]
def table(g,cap):
    a=[[ (cb(tr,cap),cost(R[n,'alone',''],cap),cost(R[n,'reuse',s],cap),cost(R[n,'rawbest',''],cap),R[n,'alone','']['fcost'],R[n,'reuse',s]['fcost']) for n,s,tr in u] for u in units(g)]; return np.array([np.mean(x,0) for x in a],float)   # C_b, C_d, C_r, ordinary, find alone, find reuse
def auc(g,ref,N):
    o=[]
    for u in units(g): o.append(100*np.mean([np.mean(hit(R[n,'reuse',s])<=GRID)-np.mean(hit(R[n,ref,''])<=GRID+(cb(tr,256000)/N if N else 0)) for n,s,tr in u]))
    return np.array(o)
def flip(d):
    d=np.asarray(d,float); s=np.zeros(1)
    for x in d: s=np.concatenate([s+x,s-x])
    return float((abs(s)>=abs(d.sum())-1e-9*max(1,abs(d).max())).mean())
def line(nm,d): d=np.asarray(d,float); n=len(d); h=_t.ppf(.975,n-1)*d.std(ddof=1)/n**.5; p=flip(d) if n<=24 else np.nan; print(f'  {nm:52s}{d.mean():+10.0f} [{d.mean()-h:+.0f},{d.mean()+h:+.0f}] p={p:.5f}  +/-/0 {(d>1e-9).sum()}/{(d<-1e-9).sum()}/{(abs(d)<=1e-9).sum()}'); return p,d.mean()-h,d.mean()+h,d.mean()
f=lambda x:'none' if x==inf else f'{x:.1f}'
if __name__=='__main__':
    T={g:table(g,256000) for g in('S1','S2','U1','U2','chain','central','phase')}; sv=lambda g:T[g][:,1]-T[g][:,2]; res={}
    print(f'{NB} blocks, {len(R)} runs\nPRIMARY (cap 256k, evaluations saved per law, exact sign flips over blocks)')
    p1=line('1. shared cells: alone - reuse',(sv('S1')+sv('S2'))/2); p2=line('2. that saving, shared minus not shared',(sv('S1')+sv('S2'))/2-(sv('U1')+sv('U2'))/2)
    q=sorted([p1[0],p2[0]]); print('  Holm: ',min(1,2*q[0]),max(q[1],min(1,2*q[0]))); res['primary']=[p1,p2]
    rng=np.random.default_rng(8)
    for g in T:
        n=len(T[g]); ix=rng.integers(n,size=(20000,n)); print(f'\n{g} ({n} units)'); res[g]={}
        for cap in CAPS:
            a=table(g,cap); 
            for nm,c in(('alone',1),('ordinary',3)):
                s=a[:,c]-a[:,2]; m=s[ix].mean(1); k=a[:,0][ix].mean(1); N=np.where(m>0,k/np.where(m>0,m,1),inf); lo,hi=np.percentile(N,[2.5,97.5],method='nearest'); pt=a[:,0].mean()/s.mean() if s.mean()>0 else inf; h=_t.ppf(.975,n-1)*s.std(ddof=1)/n**.5
                v='pays' if hi<=36 else 'does not pay' if lo>36 or s.mean()+h<=0 else 'undecided'
                ff=a[:,4].mean()-a[:,5].mean(); pred=a[:,0].mean()/ff if ff>0 else inf
                print(f'  cap {cap//1000:5d}k vs {nm:9s} C_b {a[:,0].mean():9.0f} control {a[:,c].mean():8.0f} reuse {a[:,2].mean():8.0f} saving {s.mean():+9.0f} [{s.mean()-h:+.0f},{s.mean()+h:+.0f}]  N* {f(pt)} [{f(lo)},{f(hi)}] {v}'+(f' | predicted from step-1 cost only N* {f(pred)}' if c==1 else ''))
                res[g][f'{cap}_{nm}']=dict(Cb=a[:,0].mean(),control=a[:,c].mean(),reuse=a[:,2].mean(),saving=s.mean(),ci=[s.mean()-h,s.mean()+h],N=pt,Nci=[lo,hi],verdict=v,pred=pred,never=float((m<=0).mean()))
        A=[(N,auc(g,'alone',N).mean()) for N in(1,2,3,5,10,20,36,100,None)]; print('  success-rate metric, reuse - alone (points), by N:',' '.join(f"{N or 'inf'}:{v:+.1f}" for N,v in A)); res[g]['auc']=A
        x=auc(g,'alone',None); print('    cost ignored, 95% bootstrap',np.percentile(x[ix].mean(1),[2.5,97.5]).round(1)); a=T[g]
        # second accounting: the training laws are wanted anyway; both sides pay C_b, reuse gains (N-3)*saving
        print('  training laws count as output: total saved, % of solving N laws one by one:',' '.join(f'N={N}: {100*(N-3)*(a[:,1]-a[:,2]).mean()/(a[:,0].mean()+(N-3)*a[:,1].mean()):+.1f}%' for N in(6,12,36,100)))
        te=[(n,s) for u in units(g) for n,s,_ in u]; print('  recovered at 256k / 1M: alone',*[round(np.mean([hit(R[n,'alone',''])<=c for n,_ in te]),2) for c in CAPS[1:]],'reuse',*[round(np.mean([hit(R[n,'reuse',s])<=c for n,s in te]),2) for c in CAPS[1:]],'ordinary',*[round(np.mean([hit(R[n,'rawbest',''])<=c for n,_ in te]),2) for c in CAPS[1:]],'| median step-1 cost alone',np.median([R[n,'alone','']['fcost'] for n,_ in te]),'reuse',np.median([R[n,'reuse',s]['fcost'] for n,s in te]))
    print('\naccurate but not the law itself:',sum(r['ok'] and not r['exact'] for r in R.values()),'of',sum(r['ok'] for r in R.values())); json.dump(res,open(OUT,'w'),default=float)
