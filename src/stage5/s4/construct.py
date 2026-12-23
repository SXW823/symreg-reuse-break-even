"""Variable construction by description length. Uses only equations found by the search; never System.truth or System.useful.

A *template* is a sub-expression with its variables abstracted to holes #0,#1,...; its definition is paid once.
An *instance* is a template bound to concrete raw variables of one family; the binding is paid once per family.
Templates are identified numerically (value on random inputs, up to an affine change), so a-b and b-a are the same variable."""
import sys, itertools, math; sys.path.insert(0,'shared')
import numpy as np, core
from core import ev,size,show,UN,BI,V
NP=48; _r=np.random.default_rng(12345); HOLES={f'#{i}':_r.uniform(-1.5,1.5,NP) for i in range(4)}
NODE0=len(UN)+len(BI)+len(core.CONST)
def names_in(e,out=None):
    out=[] if out is None else out
    if e[0]=='v':
        if e[1] not in out: out.append(e[1])
    elif e[0]!='c':
        for x in e[1:]: names_in(x,out)
    return out
def subtrees(e): return [e]+([] if e[0] in 'vc' else [s for x in e[1:] for s in subtrees(x)])
def rename(e,m): return ('v',m[e[1]]) if e[0]=='v' else e if e[0]=='c' else (e[0],)+tuple(rename(x,m) for x in e[1:])
def vals(e,env):
    with np.errstate(all='ignore'): v=ev(e,env)*np.ones(NP)
    return v if np.isfinite(v).all() and abs(v).max()<1e8 and v.std()>1e-9*(1+abs(v).max()) else None
def affkey(v):
    """key invariant to offset, scale and sign"""
    z=(v-v.mean())/v.std(); z=z*np.sign(z[np.argmax(abs(z)>.3)]); return tuple(np.round(z[:10],4)+0.)
def exact(v): return tuple(np.round(v[:10],6)+0.)
def template(e):
    """(key, template, binding); key is the smallest affine key over orderings of the holes; None if trivial (affine in one variable) or constant"""
    ns=names_in(e)
    if not ns or len(ns)>3: return None
    best=None
    for perm in itertools.permutations(range(len(ns))):
        t=rename(e,{n:f'#{p}' for n,p in zip(ns,perm)}); v=vals(t,HOLES)
        if v is None: return None
        k=affkey(v)
        if best is None or k<best[0]: b=[None]*len(ns); [b.__setitem__(p,n) for n,p in zip(ns,perm)]; best=(k,t,tuple(b))
    if len(ns)==1 and best[0]==affkey(HOLES['#0']): return None
    return best
_tc={}
def tpl(e):
    if e not in _tc: _tc[e]=template(e)
    return _tc[e]
class Corpus:
    """eqs: list of (family, raw variable names, [terms])"""
    def __init__(s,eqs):
        s.eqs=eqs; s.env={}
        for f,ns,_ in eqs: s.env.setdefault(f,{n:np.random.default_rng([7,i]).uniform(-1.5,1.5,NP) for i,n in enumerate(ns)})
    def total(s,lib):
        """total bits given lib: key -> template; returns bits and the instances used per family"""
        use={}; L=0.
        for f,ns,ts in s.eqs:
            bit=math.log2(NODE0+len(ns)+len(lib))
            def cost(e,top):
                if e[0] in 'vc': return bit
                t=tpl(e)
                if t and t[0] in lib:
                    a=vals(core.subst(lib[t[0]],{f'#{i}':V(n) for i,n in enumerate(t[2])}),s.env[f]); b=vals(e,s.env[f])
                    if a is None or b is None: return bit+sum(cost(x,False) for x in e[1:])
                    key=(t[0],affkey(a)); u=use.setdefault(f,{})
                    if key not in u: u[key]=core.subst(lib[t[0]],{f'#{i}':V(n) for i,n in enumerate(t[2])})
                    a=vals(u[key],s.env[f])
                    return bit if top or exact(a)==exact(b) else 2*bit
                return bit+sum(cost(x,False) for x in e[1:])
            L+=sum(cost(t,True)+bit for t in ts)
        bd=math.log2(NODE0+4); L+=sum(bd*size(t) for t in lib.values())
        nr={f:len(ns) for f,ns,_ in s.eqs}
        for f,u in use.items(): L+=sum(math.log2(1+len(lib))+len(names_in(e))*math.log2(nr[f]) for e in u.values())
        return L,use
    def instances(s,full,use):
        """instances of the closed library: every selected instance plus its parts, on the same raw variables"""
        out={}
        for f,u in use.items():
            o={}
            for e in u.values():
                for x in subtrees(e):
                    k=tpl(x) if size(x)>1 else None
                    if k and k[0] in full:
                        v=vals(x,s.env[f]); o.setdefault((k[0],affkey(v)),x)
            out[f]=o
        return out
    def build(s,maxlib=4,log=None):
        cand={}
        for f,ns,ts in s.eqs:
            for t in ts:
                for e in subtrees(t):
                    if size(e)<2: continue
                    k=tpl(e)
                    if k and (k[0] not in cand or size(k[1])<size(cand[k[0]])): cand[k[0]]=k[1]
        lib={}; L,use=s.total(lib); hist=[('(none)',L)]
        while len(lib)<maxlib:
            o=[(s.total({**lib,k:t})[0],i,k) for i,(k,t) in enumerate(cand.items()) if k not in lib]
            if not o or min(o)[0]>=L-1e-9: break
            L,_,k=min(o); lib[k]=cand[k]; hist.append((show(cand[k]),L))
        # drop entries made redundant by later ones
        for k in list(lib):
            l2={a:b for a,b in lib.items() if a!=k}
            if s.total(l2)[0]<=L: lib=l2; L=s.total(lib)[0]; hist.append(('drop '+show(cand[k]),L))
        return lib,s.instances(closure(lib),s.total(lib)[1]),hist
def closure(lib):
    """add the non-trivial parts a definition is built from: whoever defines sin(a-b) has also defined a-b"""
    out=dict(lib)
    for t in lib.values():
        for e in subtrees(t):
            k=tpl(e)
            if size(e)>1 and k and len(names_in(e))>1 and k[0] not in out: out[k[0]]=k[1]
    return out
def family_vars(use,f): return {f'w{i}':e for i,e in enumerate(use.get(f,{}).values())}
def bindings(lib,names,env=None):
    """all distinct instances of library templates on a new family's raw variables (cross-family transfer)"""
    env={n:np.random.default_rng([7,i]).uniform(-1.5,1.5,NP) for i,n in enumerate(names)}; out={}; seen=set()
    for t in lib.values():
        h=len(names_in(t))
        for b in itertools.permutations(names,h):
            e=core.subst(t,{f'#{i}':V(n) for i,n in enumerate(b)}); v=vals(e,env)
            if v is not None and affkey(v) not in seen: seen.add(affkey(v)); out[f'w{len(out)}']=e
    return out
def random_like(vars_,names,seed,sd_env,forbid):
    """E2: one random variable per constructed variable: same size, depends on >=1 raw variable, not affine-equivalent to anything in forbid
    or to a raw variable; then scaled by a constant to the constructed variable's standard deviation. sd_env: raw data arrays."""
    r=np.random.default_rng([99,seed]); g=core.Grammar({n:V(n) for n in names},p_leaf=.35); n=len(next(iter(sd_env.values())))
    env={m:np.random.default_rng([7,i]).uniform(-1.5,1.5,NP) for i,m in enumerate(names)}
    bad={affkey(v) for e in list(forbid)+[V(m) for m in names] if (v:=vals(e,env)) is not None}; out={}
    std=lambda e:np.std(ev(e,sd_env)*np.ones(n))
    for k,e0 in vars_.items():
        nv=len(names_in(e0)); s0=std(e0)
        for _ in range(200000):
            e=g.sample(r)
            if size(e)!=size(e0) or len(names_in(e))!=nv: continue
            v=vals(e,env)
            if v is None or affkey(v) in bad: continue
            with np.errstate(all='ignore'): s1=std(e)
            if not (np.isfinite(s1) and s1>1e-6): continue
            bad.add(affkey(v)); out[k]=e if .5<=s1/s0<=2 else ('mul',('c',float(s0/s1)),e); break
        else: raise RuntimeError('no random match')
    return out
