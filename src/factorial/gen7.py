"""Factorial experiment: laws are drawn by program. usage: gen7.py SEED OUT.json NBLOCKS    (no search is run here)
Raw variables a,b,c,d. Skeleton, identical in all cells: a' = -0.5a + T1 + T2 (target);  b' = c;  c' = -1.7b - 0.2c + 0.4a;  d' = 0.9b - 0.5d + 0.5a.  T = k*r*f(z):
f in sin, cos, exp;  r = 1 (half of the time) or a, b, c, d;  z = hidden variable: a short expression (3 nodes: sum, difference or product of two raw variables, 18 in all) containing exactly two raw variables.
Cells: shared S (all 6 laws of a family use the same hidden variables) or not U (every law has its own); 1 (both terms use z1) or 2 (T1 uses z1, T2 uses z2).
One block = 4 families, one per cell, 6 laws each (3 training, 3 test). Within a block the four versions of law i have the same f, r and k; hidden variables
of the same slot have the same number of nodes. So the cells differ only in the two factors."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../stage5_round2'); from solve2 import *; from screen import enum
import signal; from multiprocessing import Pool
NAMES=['a','b','c','d']; T_=2.5; NL=6; CELLS=('S1','S2','U1','U2')
def tup(e): return tuple(tup(x) if isinstance(x,list) else x for x in e)
def pool():
    """distinct expressions (up to affine change) with exactly two raw variables, 3-5 nodes, + - * exp sin cos sq only (no poles, no kinks); not a bare unary function of a shorter one"""
    P={3:[],4:[],5:[]}
    for e in enum(NAMES,5):
        if size(e) in P and len(names_in(e))==2 and e[0] in('add','sub','mul') and not any(x in repr(e) for x in("'inv'","'sqrt'")): P[size(e)].append(e)
    return P
import math; _M=dict(exp=math.exp,sin=math.sin,cos=math.cos,sq=lambda x:x*x,sqrt=lambda x:math.sqrt(abs(x)),inv=lambda x:1/x,neg=lambda x:-x)
def terms(l): return [V('a')]+[(f,z) if r is None else ('mul',V(r),(f,z)) for f,r,z in l['t']]
def make(nm,l):
    ts=terms(l); K=[-.5]+l['k']; F=eval('lambda a,b,c,d:'+'+'.join(f'({k})*{show(t)}' for k,t in zip(K,ts)),dict(_M))
    def rhs(t,s):
        a,b,c,d=s
        try: x=F(a,b,c,d)
        except OverflowError: x=1e9
        return np.array([min(max(x,-1e9),1e9),c,-1.7*b-.2*c+.4*a,.9*b-.5*d+.5*a])
    s=System(nm,nm.rsplit('_',1)[0],NAMES,rhs,0,None,lambda r,w:r.uniform(-1.5*(1.25 if w else 1),1.5*(1.25 if w else 1),4),T=T_,dt=T_/250,useful={})
    s.truth=lambda e:sum(k*ev(t,e) for k,t in zip(K,ts)); return s
def good(nm,l):
    """same identifiability rule as stage 5 (NMSE<1e-17, condition<1e4, wide error<1e-5, 0 of 60+60 starts rejected), fixed T; plus each hidden term carries >=10% of the target's spread"""
    s=make(nm,l); SY[nm]=s; ts=terms(l)
    if max(map(size,ts))>14: return False
    def al(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,al); signal.alarm(20)
    try:
        r=np.random.default_rng(5); t=np.arange(0,s.T,s.dt)
        for w in(False,True):
            for _ in range(60):
                z=core.solve_ivp(s.rhs,(0,s.T),s.ic(r,w),t_eval=t,rtol=1e-8,atol=1e-8)
                if not(z.success and z.y.shape[1]==len(t) and np.abs(z.y).max()<30): return False
        for sd in(190,191,192):
            q=resid(s,ts,sd)
            if not(q[0]<1e-17 and q[1]<1e-17 and q[2]<1e4 and q[3]<1e-5): return False
        env,P,y,n=core.Data(s,190).tr; return all(abs(k)*(P@(ev(t,env)*np.ones(n))).std()>=.1*y.std() for k,t in zip(l['k'],ts[1:]))
    except(RuntimeError,TimeoutError,FloatingPointError): return False
    finally: signal.alarm(0)
def block(a):
    S,b,P=a; r=np.random.default_rng([S,7,b]); sz=[3,3]; used=[]; tries=0
    def draw(j):
        while True:
            z=P[sz[j]][r.integers(len(P[sz[j]]))]
            if z not in used: return z
    def ft(prev):
        while True:
            t=[(str(r.choice(['sin','cos','exp'])),[None,None,None,None,"a","b","c","d"][r.integers(8)]) for _ in(0,1)]
            if t[0]!=t[1] and sorted(map(str,t)) not in prev: return t,[float(round(r.choice([-1,1])*r.uniform(.4,1.4),2)) for _ in(0,1)]
    while True:        # shared hidden variables; redrawn if the first law cannot be completed
        used=[]; sh=[draw(0)]; used.append(sh[0]); sh.append(draw(1)); used.append(sh[1]); out={c:[] for c in CELLS}; prev=[]; fail=False
        for i in range(NL):
            for k in range(60):
                tries+=1
                if k%6==0: u=[draw(0)]; used.append(u[0]); u.append(draw(1)); used.pop()
                t,K=ft(prev); ok=True; L={}
                for c in CELLS:
                    z=sh if c[0]=='S' else u; z=z if c[1]=='2' else [z[0],z[0]]; L[c]=dict(t=[(t[j][0],t[j][1],z[j]) for j in(0,1)],k=K)
                    if not good(f'{c}b{b}_{i}',L[c]): ok=False; break
                if ok: break
            if not ok: fail=True; break
            used+=u; prev.append(sorted(map(str,t))); [out[c].append(L[c]) for c in CELLS]
        if not fail: return b,sz,[show(z) for z in sh],out,tries
def load(p):
    FAMS={}
    for b,_,_,out,_ in json.load(open(p)):
        for c in CELLS:
            fam=f'{c}b{b}'; FAMS[fam]=[]
            for i,l in enumerate(out[c]): l=dict(t=[(f,rr,tup(z)) for f,rr,z in l['t']],k=l['k']); nm=f'{fam}_{i}'; SY[nm]=make(nm,l); SY[nm].true=terms(l); FAMS[fam].append(nm)
    return FAMS
if __name__=='__main__':
    S,out,N=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); t=time.time(); P=pool(); print('hidden-variable pool',{k:len(v) for k,v in P.items()},flush=True); B=[]
    with Pool(4) as Q:
        for x in Q.imap_unordered(block,[(S,b,P) for b in range(N)],chunksize=1): B.append(x); print(x[0],x[1],x[2],'tries',x[4],round(time.time()-t),'s',flush=True)
    json.dump(sorted(B,key=lambda x:x[0]),open(out,'w')); print('done',round(time.time()-t),'s')
