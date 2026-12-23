"""S*: one per-law solver used on both sides of the comparison (plan: ../PLAN.md). Data only, never the true law.
Step 1  find the hidden variables of ONE law. y is modelled as raw terms + sum over chosen z of [g(z) or r*g(z)], g = free smooth function (Chebyshev, degree DEG), r = raw variable.
        z runs through the grammar's expressions with >=2 raw variables from short to long. Singles first, then pairs grown from the best TOP singles, for r in {1}, then r in {1, raw}.
        A least-squares fit with k columns is charged k^2/36 evaluations, as in all earlier stages. Stops at the first fit below ACC.
Step 2  ordinary search with raw variables + the z found. Everything is charged.
With a library (reuse), step 1 first tries the library's variables, singles and pairs; if none fits below ACC it goes on exactly as without a library."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../src/stage5_round2'); from solve2 import *; import screen as SC
LO=(8,1e-5); HI=(14,1e-2); HI2=(14,1e-5); TOP=5; ACC=-5.; CAPE=150000; GOOD=-1.; GAPV=-1.; GAPS=-2.; REF=10; GAP=.5
class NP:
    def __init__(s,name,seed):
        s.d=s4lib.Data(SY[name],seed); s.n=list(SY[name].names); s.cost=0.; s.c={}; s.nfit=0
        s.base=[np.stack([P@np.ones(n)]+[P@env[v] for v in s.n],1) for env,P,y,n in(s.d.tr,s.d.va)]
    def col(s,z,l,DEG):
        if (z,l,DEG) in s.c: return s.c[z,l,DEG]
        D=(s.d.tr,s.d.va)
        with np.errstate(all='ignore'): vs=[ev(z,env)*np.ones(n) for env,P,y,n in D]
        if not all(np.isfinite(v).all() and abs(v).max()<1e6 for v in vs): o=None
        else:
            lo,hi=min(v.min() for v in vs),max(v.max() for v in vs); o=[]
            for v,(env,P,y,n) in zip(vs,D):
                T=np.polynomial.chebyshev.chebvander((2*v-lo-hi)/(hi-lo),DEG)[:,1:]
                o.append(P@np.concatenate([T]+([T*env[r][:,None] for r in s.n] if l else []),1))
        s.c[z,l,DEG]=o; return o
    def fit(s,Z,l,cfg):
        DEG,RC=cfg; C=[s.col(z,l,DEG) for z in Z]
        if any(c is None for c in C): return 9.
        A,B=[np.concatenate([s.base[i]]+[c[i] for c in C],1) for i in(0,1)]; s.cost+=A.shape[1]**2/36; s.nfit+=1; sc=np.linalg.norm(A,axis=0)+1e-300
        y,z=s.d.tr[2],s.d.va[2]; w=np.linalg.lstsq(A/sc,y,rcond=RC)[0]; return float(np.log10(max(((A/sc@w-y)**2).mean()/y.var(),((B/sc@w-z)**2).mean()/z.var())+1e-30))
def candidates(names):
    """short to long; an expression whose outermost operator is a one-argument function is skipped, because g already covers it"""
    return [e for e in SC.enum(names,5 if len(names)<=4 else 3) if len(e)==3]
def find(name,seed,lib=()):
    """lib: variables known from other laws, tried first. returns the variables found, the fit reached and the cost"""
    F=NP(name,seed); best=(F.fit([],0,LO),[]); out=lambda how:dict(z=best[1],fit=best[0],cost=int(F.cost)+1,how=how,nfit=F.nfit)
    if best[0]<=-14: return out('linear')
    class Stop(Exception): pass
    def test(Z,l,cfg,how):
        nonlocal best
        if F.cost>CAPE: raise Stop('cap')
        v=F.fit(Z,l,cfg); best=min(best,(v,list(Z)),key=lambda t:t[0])
        if v<=ACC: raise Stop(how)
        return v
    def singles(A,l): return [[(test([z],l,c,f'single{l}'),size(z),z) for z in A] for c in((LO,HI) if l==0 else (LO,))]
    def pairs(R,l,B):
        a=list(dict.fromkeys(z for r in R for _,_,z in sorted(r,key=lambda t:t[:2])[:TOP if len(B)>20 else None]))   # <=20 short expressions: all pairs, best singles first
        for c in((LO,HI2) if l==0 else (LO,)):
            seen=set(); q=[]
            for x in a:
                for y in B:
                    if x!=y and frozenset((x,y)) not in seen: seen.add(frozenset((x,y))); q.append(test([x,y],l,c,f'pair{l}'))
            q.sort()
            if len(q)>1 and q[0]<=best[0] and q[0]<=GAPV and q[1]-q[0]>=GAP: raise Stop(f'gap{l}')   # one pair stands out clearly although g is too coarse for an exact fit
    try:
        if lib:
            for l in(0,1): pairs(singles(lib,l),l,lib)
            # no exact fit: keep the best library set if it clearly beats REF sets of the same size drawn from the ordinary enumeration (same gap rule as below; the draws are charged)
            v0,Z0=best; C0=[z for z in candidates(F.n) if size(z)<=3 and z not in lib]; g=np.random.default_rng([seed,len(lib)]); k=max(1,len(Z0)); ref=[]
            for _ in range(REF): ref.append(test([C0[i] for i in g.choice(len(C0),k,replace=False)],1 if len(F.n)<=4 else 0,LO,'reference'))
            if Z0 and v0<=(GAPV if k==2 else GAPS) and min(ref)-v0>=GAP: best=(v0,Z0); raise Stop('gap')
        L=candidates(F.n); S=[z for z in L if size(z)<=3]; long=[z for z in L if size(z)>3]
        def lone(R):
            """one single variable stands out clearly and explains 99%: stop"""
            m={}
            for r in R:
                for v,_,z in r: m[z]=min(v,m.get(z,9.))
            q=sorted(m.values())
            if len(q)>1 and q[0]<=best[0] and q[0]<=GAPS and q[1]-q[0]>=GAP: raise Stop('gap single')
        r0=singles(S,0); lone(r0); pairs(r0,0,S); r1=singles(S,1); lone(r1); pairs(r1,1,S); singles(long,0); singles(long,1)
    except Stop as e: return out(('library ' if lib and all(z in lib for z in best[1]) else '')+str(e))
    return out('none')
def solve_law(name,seed,B,lib=(),tag='sstar'):
    f=find(name,seed,lib); at=raw(SY[name]); good=f['fit']<=GOOD
    f['z']=sorted(f['z'],key=repr)   # fixed order: the same variables give the same search with and without a library
    if good: at={**at,**{f'w{i}':z for i,z in enumerate(f['z'])}}
    r=run(name,at,max(int(B-f['cost']),1000),seed,tag); return dict(sys=name,seed=seed,hit=r['hit']+f['cost'] if r['ok'] else -1,ok=bool(r['ok']),raw=r['raw'],fcost=f['cost'],how=f['how'],fit=round(f['fit'],1),z=[show(z) for z in f['z']] if good else [],zz=f['z'] if good else [])
