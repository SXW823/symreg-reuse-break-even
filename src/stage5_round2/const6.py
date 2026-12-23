"""Which numbers can be written with the grammar's constants 0.5, 1, 2 and its operators, and with how few nodes? By program, same rule for every law."""
import numpy as np, itertools, bisect
from math import exp,sin,cos,sqrt
C0=(.5,1.,2.); KEY=lambda v:float(f'{v:.11g}'); MAXT=6
TAB={}          # value -> (nodes, expression)
_by={1:[]}
for c in C0: TAB[KEY(c)]=(1,('c',c)); _by[1].append((c,('c',c)))
def _un(v):
    yield 'exp',exp(v) if v<8 else None
    yield 'sin',sin(v); yield 'cos',cos(v); yield 'sqrt',sqrt(abs(v)); yield 'sq',v*v; yield 'inv',1/v if v else None; yield 'neg',-v
for s in range(2,MAXT+1):
    _by[s]=[]
    def put(v,e):
        if v is None or not 1e-5<abs(v)<1e4: return
        k=KEY(v)
        if k not in TAB: TAB[k]=(s,e); _by[s].append((v,e))
    for v,e in _by[s-1]:
        for o,r in _un(v): put(r,(o,e))
    for i in range(1,s-1):
        for (a,ea),(b,eb) in itertools.product(_by[i],_by[s-1-i]): put(a+b,('add',ea,eb)); put(a-b,('sub',ea,eb)); put(a*b,('mul',ea,eb))
SMALL=[(v,n,e) for v,(n,e) in TAB.items() if n<=5]
_memo={}
def const(t,cap=11):
    """(nodes, expression) of the shortest way found to write t: the full table up to 6 nodes, plus one more binary or unary step on top of it"""
    k=KEY(t)
    if k in _memo: return _memo[k]
    best=TAB.get(k)
    if best is None:
        o=[]
        def look(v,wrap,extra):
            r=TAB.get(KEY(v)) if v else None
            if r and r[0]+extra<=cap: o.append((r[0]+extra,wrap(r[1])))
        look(-t,lambda e:('neg',e),1); look(1/t,lambda e:('inv',e),1); look(t*t if t>0 else 0,lambda e:('sqrt',e),1)
        if t>0: look(sqrt(t),lambda e:('sq',e),1); look(np.log(t),lambda e:('exp',e),1)
        for v,n,e in SMALL:
            look(t-v,lambda x,e=e:('add',e,x),n+1); look(v-t,lambda x,e=e:('sub',e,x),n+1); look(t+v,lambda x,e=e:('sub',x,e),n+1); look(t/v,lambda x,e=e:('mul',e,x),n+1)
        best=min(o,key=lambda x:x[0]) if o else (99,None)
    _memo[k]=best; return best
size_=lambda e:1 if e[0] in 'vc' else 1+sum(size_(x) for x in e[1:])
def times(c,e):
    """shortest way to write c*e with e non-constant, None if c cannot be written"""
    if KEY(c)==1.: return e
    o=[]
    if KEY(c)==-1.: o.append(('neg',e))
    n,k=const(c)
    if k: o.append(('mul',k,e))
    if e[0]=='sq' and c>0:         # k*x^2 = (sqrt(k)*x)^2
        n,k=const(sqrt(c))
        if k: o.append(('sq',('mul',k,e[1])))
    return min(o,key=size_) if o else None
def denom(*parts):
    """shortest way to write s*(a+b*x+...) over all overall factors s (the fitted coefficient absorbs s). parts: (number, expression or None)"""
    S={1.}|{1/abs(c) for c,_ in parts}|{v/abs(c) for c,_ in parts for v,(n,_) in TAB.items() if n<=3 and v>0}; best=None
    for s in S:
        o=[]
        for c,e in parts: o.append(const(c*s)[1] if e is None else times(c*s,e))
        if any(x is None for x in o): continue
        t=o[0]
        for x in o[1:]: t=('add',t,x)
        if best is None or size_(t)<size_(best): best=t
    return best
if __name__=='__main__':
    print(len(TAB)); from collections import Counter; print(Counter(n for n,_ in TAB.values()))
    for t in (.15,-.02,.02,50,.1,-.1,.2,-.2,5,10,.8,1.25,.64,1.44,1.2,-.3,.3,-.8,-1/1.2,-.05,.25,.01,4): print(t,const(t))
