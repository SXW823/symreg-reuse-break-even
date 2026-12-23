"""Integration only, no search: share of starting points whose trajectory is rejected (|y|>1e3 or integrator failure) for each law and time span."""
import fam5; from fam5 import *; from multiprocessing import Pool
def one(s,r,w):
    t=np.arange(0,s.T,s.dt); z=core.solve_ivp(s.rhs,(0,s.T),s.ic(r,w),t_eval=t,rtol=1e-8,atol=1e-8); return z.success and z.y.shape[1]==len(t) and np.abs(z.y).max()<1e3, np.abs(z.y).max()
def rate(a):
    nm,T,n=a; f,i=nm.rsplit('_',1); fam5.define({nm:T}); s=SY[nm]; r=np.random.default_rng(5); o=[[one(s,r,w) for _ in range(n)] for w in (False,True)]
    return nm,T,[round(1-float(np.mean([k for k,_ in x])),3) for x in o],float(np.median([m for _,m in o[0]]))
if __name__=='__main__':
    sp=json.load(open('spans.json'))
    with Pool(4) as P:
        for x in P.imap(rate,[(n,T,60) for n,T in sp.items()]): print(*x,flush=True)
