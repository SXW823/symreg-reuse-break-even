"""Round 2: identifiability and integration only; no search. Same rule as round 1 including amendment 1: per law the longest T in 5, 2.5, ... 0.156 (dt=T/250)
at which the true terms refitted to data seeds 190-192 reach NMSE<1e-17 on training and validation windows, condition number<1e4, error on wide initial
conditions<1e-5, and none of 60 ordinary + 60 wide starting points is rejected. Terms <=14 nodes, at most 5 terms + constant. A law that fails at every T is
dropped; a family needs at least NTRAIN+1 laws. Writes spans6.json and laws6.json."""
import signal,fam6; from fam6 import *; from multiprocessing import Pool
TS=[5/2**k for k in range(6)]
def rejected(s,n=60):
    r=np.random.default_rng(5); t=np.arange(0,s.T,s.dt); bad=0
    for w in (False,True):
        for _ in range(n):
            z=core.solve_ivp(s.rhs,(0,s.T),s.ic(r,w),t_eval=t,rtol=1e-8,atol=1e-8); bad+=not(z.success and z.y.shape[1]==len(t) and np.abs(z.y).max()<1e3)
    return bad
def chk(a):
    nm,T=a; fam6.define({nm:T}); s=SY[nm]; ts=TERMS[nm]
    if max(map(size,ts))>14 or len(ts)>5: return nm,T,False,'not writable within the caps'
    def al(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,al); signal.alarm(40)
    try:
        r=np.max([resid(s,ts,sd) for sd in (190,191,192)],0).tolist(); ok=r[0]<1e-17 and r[1]<1e-17 and r[2]<1e4 and r[3]<1e-5; m=rejected(s) if ok else -1
        return nm,T,bool(ok and m==0),' '.join(f'{z:.0e}' for z in r)+(f' rejected {m}/120' if m>=0 else '')
    except (RuntimeError,TimeoutError) as e: return nm,T,False,type(e).__name__
    finally: signal.alarm(0)
if __name__=='__main__':
    span={}; laws={}
    with Pool(4) as P: R=P.map(chk,[(n,T) for f in FAM6 for n in FAM6[f] for T in TS],chunksize=1)
    for f in FAM6:
        for n in FAM6[f]:
            q=[r for r in R if r[0]==n]; ok=[r for r in q if r[2]]
            if ok: span[n]=ok[0][1]; laws.setdefault(f,[]).append(n)
            print(n,'T =',ok[0][1] if ok else 'DROPPED',ok[0][3] if ok else [r[3] for r in q],'terms',[show(t) for t in TERMS[n]])
    json.dump(span,open('spans6.json','w'),indent=0); json.dump(laws,open('laws6.json','w')); print({f:len(laws.get(f,[])) for f in FAM6})
