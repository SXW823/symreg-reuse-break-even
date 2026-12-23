"""Round 2: structured solver used inside the new construction procedure. Data only, never the true law.
A right-hand side is sought in the form  sum of a few terms r*f(z):  z = a short expression (constants allowed), f = one unary operator of the grammar or none,
r = 1, a raw variable (level 1) or also a product of two raw variables (level 2). One dense least-squares fit per z tells whether such a form is exact;
backward elimination then extracts the few terms. Cost: k^2/36 evaluations per least-squares fit with k columns, exactly as in stage 4."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../stage5')
from arms5 import *
from scipy.linalg import qr
FNS=[u for u in UN if u!='neg']; NPT=60
POLY=('sq',)
def zs(names,maxsize,maxn=10**9):
    """distinct polynomial expressions of the raw variables and the grammar's constants, short to long. Nested unary functions are left out because f(z) already
    applies one. Offsets count as different (1+x and 2+x have different inverses); from 4 nodes on, multiples of an earlier expression are skipped."""
    env={n:np.random.default_rng([7,i]).uniform(.2,1.7,NPT) for i,n in enumerate(names)}; val={V(n):env[n] for n in names}; val.update({('c',c):np.full(NPT,c) for c in core.CONST}); by={1:list(val)}
    nk=lambda v:tuple(np.round(v[:10]/v[np.argmax(abs(v))],6)+0.); seen={exact(v) for v in val.values()}; ratio={nk(v) for v in val.values()}; n=len(names)
    for x in names: yield V(x)
    for s in range(2,maxsize+1):
        by[s]=[]; C=[(u,a) for a in by[s-1] for u in POLY]
        for i in range(1,s-1):
            for a in by[i]:
                for b in by[s-1-i]: C+=[(o,a,b) for o in BI if o=='sub' or repr(a)<=repr(b)]
        for e in C:
            if not names_in(e): continue
            v=(UN[e[0]](val[e[1]]) if len(e)==2 else BI[e[0]](val[e[1]],val[e[2]]))*np.ones(NPT)
            if v.std()<1e-9 or exact(v) in seen or exact(-v) in seen: continue
            if s>3 and nk(v) in ratio: continue
            seen.add(exact(v)); ratio.add(nk(v)); val[e]=v; by[s].append(e); n+=1; yield e
            if n>=maxn: return
class Fit:
    """one law, one data set: weak-form columns for r*f(z), dense and sparse fits, and the cost of every fit"""
    def __init__(s,name,seed):
        s.d=s4lib.Data(SY[name],seed); s.names=list(SY[name].names); s.cost=0.; s.cache={}
    def col(s,e):
        """weak-form values of an expression on training and validation windows, None if invalid"""
        if e not in s.cache:
            o=[]
            for env,P,y,n in (s.d.tr,s.d.va):
                with np.errstate(all='ignore'): v=ev(e,env)*np.ones(n)
                if not np.isfinite(v).all() or abs(v).max()>1e6: o=None; break
                o.append(P@v)
            s.cache[e]=o
        return s.cache[e]
    def y(s): return s.d.tr[2],s.d.va[2]
    def ls(s,es):
        """least squares on given columns (constant added): NMSE on training and validation, scaled coefficients, QR for elimination"""
        C=[s.col(('c',1.))]+[s.col(e) for e in es]; A=np.stack([c[0] for c in C],1); B=np.stack([c[1] for c in C],1); sc=np.linalg.norm(A,axis=0)+1e-300; y,z=s.y(); s.cost+=max(1.,A.shape[1]**2/36)
        U,S,Vt=np.linalg.svd(A/sc,full_matrices=False); k=S>1e-11*S[0]; w=Vt[k].T@((U[:,k].T@y)/S[k]); w+=Vt[k].T@((U[:,k].T@(y-A/sc@w))/S[k])
        return ((A/sc@w-y)**2).mean()/y.var(),((B/sc@w-z)**2).mean()/z.var(),w,((Vt[k]/S[k,None])**2).sum(0),int(k.sum())
def products(names): return [('mul',V(a),V(b)) if a!=b else ('sq',V(a)) for i,a in enumerate(names) for b in names[i:]]
def expand(z,names,level):
    R=[None]+[V(v) for v in names]+(products(names) if level==2 else []); F=[z]+[(u,z) for u in FNS]; out=[r for r in R if r]
    for f in F:
        for r in R: out.append(f if r is None else ('mul',r,f))
    return out
def sparse(F,es,kmax=5,tol=1e-15):
    """few terms out of an exact dense fit: drop near-duplicate columns, then repeatedly drop the column whose removal raises the residual least"""
    es=[e for e in es if F.col(e) is not None]; A=np.stack([F.col(e)[0] for e in es],1); A=A-A.mean(0); nr=np.linalg.norm(A,axis=0); ok=nr>1e-9; es=[e for e,o in zip(es,ok) if o]; A=(A/np.where(nr>0,nr,1))[:,ok]
    keep=[]; Q=np.zeros((len(A),0))      # shortest expressions first; skip columns already spanned
    for i in sorted(range(len(es)),key=lambda i:size(es[i])):
        r=A[:,i]-Q@(Q.T@A[:,i]); r-=Q@(Q.T@r); n=np.linalg.norm(r)
        if n>1e-6: keep.append(es[i]); Q=np.c_[Q,r/n]
    es=keep; best=None
    while es:
        a,b,w,h,rk=F.ls(es)
        if max(a,b)<tol and len(es)<=kmax: best=(list(es),max(a,b))
        if a>1e-12 or len(es)==1: break
        inc=w[1:]**2/np.maximum(h[1:],1e-300); m=1
        if len(es)>25: m=3
        dr=set(np.argsort(inc)[:m]); es=[e for i,e in enumerate(es) if i not in dr]
    return best
def solve(name,seed,hint=(),cap=12000,near=-14.,maxsize=5):
    """returns dict(terms, z, cost). hint: expressions z tried first (those that solved an earlier training law)"""
    F=Fit(name,seed); nv=len(F.names); L=list(zs(F.names,maxsize)); short=[z for z in L if size(z)<=3]; plan=[(z,1) for z in hint]+[(z,2) for z in hint]+[(z,1) for z in short]+[(z,2) for z in short]+[(z,1) for z in L if size(z)>3]+[(z,2) for z in L if size(z)>3]
    res=[]
    for z,l in plan:
        if F.cost>cap: break
        es=[e for e in expand(z,F.names,l) if F.col(e) is not None]; a,b,*_=F.ls(es); v=np.log10(max(a,b)+1e-30); res.append((v,show(z),l))
        if a<10**near:
            r=sparse(F,es)
            if r: return dict(terms=r[0],z=z,level=l,cost=int(F.cost),nmse=r[1],top=sorted(res)[:3])
    return dict(terms=None,z=None,cost=int(F.cost),top=sorted(res)[:3])
