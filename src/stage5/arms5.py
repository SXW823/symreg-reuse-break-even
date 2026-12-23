"""Arms of stage 5. The builder (s4/build2.py, screen.py, construct.py) and the search are the frozen stage-4 files; only the controls below are new."""
from fam5 import *
import screen as SC, functools
from screen import Screen
import s4lib
s4lib.Data=functools.lru_cache(maxsize=4)(core.Data)   # same data, not regenerated for every arm; run() looks Data up in s4lib
RAWCFG=dict(tour=3,lam=.01)     # best configuration for raw-only search in stages 1-2
GEN={n:np.random.default_rng([7,i]).uniform(-1.5,1.5,48) for i,n in enumerate('abcdef')}
def enum2(names,maxsize):
    """like screen.enum but also yields non-affine functions of a single raw variable"""
    keep=SC.names_in
    SC.names_in=lambda e,out=None:[0,0]     # the frozen enumerator skips expressions with one variable; this lifts that test only
    try: yield from SC.enum(names,maxsize)
    finally: SC.names_in=keep
def screen_two(name,seed,top=20,maxn=1500,stop=-11.,capA=60000):
    """control: enumeration on ONE new law, no learning, able to find two variables at once.
    A: all pairs of the simplest expressions (sum, difference, product of two raw variables; with <=3 raw variables also each unary function of one).
    B: every short expression alone, as in stage 4 but including functions of one raw variable (at most `maxn`).
    C: all pairs of the best `top` of B. Stops as soon as a fit reaches the accuracy of an exact law (NMSE<1e-11); otherwise keeps the best pair seen.
    Cost k^2/36 per least-squares fit with k columns, as in stage 4. A is skipped when it would cost more than capA (only for >=6 raw variables)."""
    S=Screen(name,seed); nm=SY[name].names; m=len(nm); cost=0.; best=(9.,None)
    def pair(a,b):
        nonlocal cost,best
        v=S.fit(S.cols([a,b])); cost+=S.k**2/36
        if v<best[0]: best=(v,[a,b])
        return v<=stop
    E2=[e for e in enum2(nm,3) if len(names_in(e))==2 and size(e)==3]+([e for e in enum2(nm,2)] if m<=3 else [])
    if len(E2)*(len(E2)-1)/2*(1+m)**2*15**2/36<=capA:
        for i in range(len(E2)):
            for j in range(i):
                if pair(E2[j],E2[i]): return best[1],int(cost),best[0]
    r=[]
    for j,e in enumerate(enum2(nm,5 if m<=4 else 3)):
        if j>=maxn: break
        v=S.score(e); r.append((v,size(e),e)); cost+=S.k**2/36
        if v<=stop: return [e],int(cost),v
    r.sort(key=lambda t:t[:2]); r=r[:top]
    for i in range(len(r)):
        for j in range(i):
            if pair(r[j][2],r[i][2]): return best[1],int(cost),best[0]
    return best[1],int(cost),best[0]
def controls5(own,s,draw,env,real):
    """E2 of stage 4 (same grammar, same number of raw variables, size within 1, same std, |z-mean|<=6 std, not equivalent to anything known).
    Small one-variable expressions can run out of distinct matches, so after every 3000 failures the size tolerance grows by 1."""
    r=np.random.default_rng([draw,seedof(s.name)]); n=len(next(iter(env.values()))); f=lambda e:ev(e,env)*np.ones(n)
    pool=sorted({v for e in own.values() for v in names_in(e)}); seen=[env[v] for v in s.names]+[f(e) for e in list(real)+list(own.values())]; g=core.Grammar({v:V(v) for v in pool},p_leaf=.35); out={}
    for e in own.values():
        s0=f(e).std(); nv=len(names_in(e)); sz=size(e); k=0
        while True:
            x=g.sample(r); k+=1
            if abs(size(x)-sz)>1+k//3000 or len(names_in(x))!=nv or size(x)>14: continue
            with np.errstate(all='ignore'): z=f(x)
            if not np.isfinite(z).all() or z.std()<1e-3 or abs(z-z.mean()).max()>6*z.std(): continue
            if max(abs(np.corrcoef(z,w)[0,1]) for w in seen)>.999: continue
            break
        seen.append(z); out[f'z{len(out)}']=('mul',('c',float(s0/z.std())),x)
    return out
def arm(name,arm_,at,B,seed,seeds=()):
    """one run -> small record; 'hit' includes the enumeration cost of the screen arm; inf is stored as -1"""
    c0=0; info={}
    if arm_=='screen': zs,c0,v=screen_two(name,seed); at={**at,**{f'w{i}':e for i,e in enumerate(zs)}}; info=dict(screen_cost=c0,screen_vars=[show(e) for e in zs],screen_fit=round(v,2))
    r=run(name,at,B,seed,arm_,seeds=seeds,cfg=RAWCFG if arm_=='rawbest' else {})
    return dict(sys=name,arm=arm_,seed=seed,hit=r['hit']+c0 if r['hit']>0 else -1,ok=r['ok'],ood=r['ood'],val=r['val'],evals=r['evals'],bad=r['bad'],dup=r['dup'],cpu=round(r['cpu'],2),natoms=len(at),eq=r['eq'],**info)
