"""Round 2 construction procedure. Input: the training laws of ONE family (trajectories only). Output: at most KMAX variables and the cost.
1. Each training law is solved with solve2.solve (cap evaluations per law). Expressions z that solved one law are tried first on the others.
2. Variables are the non-affine building blocks of the solved equations. If nothing was solved the family gets no variable (plain raw search)."""
from solve2 import *
CAP=15000; KMAX=3
def solve_all(train,rep,cap=CAP):
    sol={}; cost={n:0 for n in train}; hints=[]
    for i,n in enumerate(train):
        nv=len(SY[n].names); r=solve(n,20000+100*rep+i,hint=tuple(hints),cap=cap,maxsize=6 if nv<=2 else 5); cost[n]+=r['cost']
        if r['terms']:
            sol[n]=r
            if r['z'] not in hints: hints.append(r['z'])
    for i,n in enumerate(train):       # a law that failed before any hint existed gets one more look, at the hints only
        if n not in sol and hints and train.index(n)<max(train.index(m) for m in sol):
            r=solve(n,20000+100*rep+i,hint=tuple(hints),cap=0,maxsize=1); cost[n]+=r['cost']
            if r['terms']: sol[n]=r
    return sol,sum(cost.values())
def blocks(sol):
    """every non-affine building block of the solved equations, once per affine-equivalence class: [expression, laws containing it, is it a whole term]"""
    c={}
    for n,r in sol.items():
        for t in r['terms']:
            for e in subtrees(t):
                k=tpl(e) if size(e)>1 else None
                if k: x=c.setdefault((k[0],k[2]),[e,set(),False]); x[1].add(n); x[2]|=e==t
    return list(c.values())
def choose(sol,kmax=KMAX):
    """blocks shared by more training laws first, then whole terms, then shorter ones"""
    b=blocks(sol); b.sort(key=lambda x:(-len(x[1]),not x[2],size(x[0]))); return [x[0] for x in b[:kmax]]
def build2(train,rep):
    sol,c=solve_all(train,rep); return dict(train=list(train),rep=rep,spent=c,vars=choose(sol),solved={n:r['terms'] for n,r in sol.items()},info={n:(show(r['z']),r['level'],r['cost']) for n,r in sol.items()})
