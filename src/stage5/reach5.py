"""Which laws contain a variable that the frozen construction could in principle deliver? Uses the true equations only: no data, no search.
E: the enumeration form of screen.py - an expression z of >=2 raw variables, <=5 nodes, such that the true right-hand side is a linear combination of
   {1, z, f(z)} x {1, raw variables} + raw variables (exact on random points). Such a z must serve >=2 laws of the family to be accepted.
S: the route through solved training equations - a non-affine sub-expression of the true terms (any number of raw variables) that occurs in >=2 laws.
Writes reach5.json: law -> flags; family -> shared variables."""
from arms5 import *
POS={'lotka','bruss','selkov','oregon'}
def cols(zs,env,names,n):
    R=[np.ones(n)]+[env[v] for v in names]; F=list(R)
    for z in zs:
        with np.errstate(all='ignore'): zv=ev(z,env)*np.ones(n); G=[zv]+[UN[u](zv) for u in SC.FN]
        F+=[g*r for g in G if np.isfinite(g).all() and abs(g).max()<1e6 for r in R]
    return np.stack(F,1)
def exact_span(A,y):
    s=np.linalg.norm(A,axis=0); s[s==0]=1; w=np.linalg.lstsq(A/s,y,rcond=1e-11)[0]; return np.linalg.norm(A/s@w-y)/np.linalg.norm(y-y.mean())<1e-8
def fam_job(f):
    s0=SY[GROUP5[f][0]]; names=s0.names; r=np.random.default_rng(0); n=600; env={v:(r.uniform(.05,3,n) if f in POS else r.uniform(-2.5,2.5,n)) for v in names}
    Y={l:SY[l].truth(env) for l in GROUP5[f]}; base=cols([],env,names,n); trivial={l:bool(exact_span(base,y)) for l,y in Y.items()}; ok={}
    for z in SC.enum(names,5):
        A=cols([z],env,names,n); g=[l for l,y in Y.items() if exact_span(A,y)]
        if len(g)>=2: ok[show(z)]=g
    sub={}
    for l in GROUP5[f]:
        ts=[t for nm,_,t in FAM[f] if nm==l][0]
        for t in ts:
            for e in subtrees(t):
                k=tpl(e) if size(e)>1 else None
                if k: sub.setdefault((k[0],k[2]),(show(e),set()))[1].add(l)
    shared={a:sorted(b) for a,b in sub.values() if len(b)>=2}
    return f,ok,shared,trivial
GROUP5=json.load(open(H5+'/laws5.json'))
if __name__=='__main__':
    from multiprocessing import Pool; out={}; law={}
    with Pool(4) as P:
        for f,ok,sh,tr in P.imap(fam_job,GROUP5):
            for l in GROUP5[f]: law[l]=dict(E=any(l in g for g in ok.values()),S=any(l in g for g in sh.values()),linear=tr[l])
            short=dict(sorted(ok.items(),key=lambda t:(-len(t[1]),len(t[0])))[:6]); out[f]=dict(E=short,nE=len(ok),S=sh)
            print(f,'\n  E',len(ok),{k:[x[-1] for x in v] for k,v in short.items()},'\n  S',{k:[x[-1] for x in v] for k,v in sh.items()},flush=True)
    json.dump(dict(law=law,fam=out),open('reach5.json','w'),indent=0); print('laws with E',sum(v['E'] for v in law.values()),'S',sum(v['S'] for v in law.values()),'neither',[k for k,v in law.items() if not(v['E'] or v['S'])])
