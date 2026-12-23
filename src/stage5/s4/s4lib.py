"""Stage 4 shared pieces: training searches, corpus, arms, scoring. Search core and success rule come from stage1-2."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/shared',H+'/seeded',H+'/s12']
import numpy as np, zlib, time, json, pickle, core, systems, precise
from core import V,ev,size,show,subst,Data
from evosearch import evosearch,ood,eqs,set_seeds
from construct import *
DEV='toda fput_a sine_chain kepler softened expwell kuramoto cubic_sync'.split()
VAL='toda_soft fput_b morse inv_cube yukawa log_pot kuramoto2 exp_sync'.split()
SY={s.name:s for s in systems.all_systems() if s.name in DEV+VAL}
from extra_systems import extra,easy
for s in easy(): SY[s.name]=s
EXTRA=[]
for s,_ in extra(): SY[s.name]=s; EXTRA.append(s.name)
HIT=precise.HIT; CFG=dict(pop=300,tour=5,stall=5000,lam=.03,pterm=.5)   # locked by stage 1-2 (configuration 7)
def raw(s): return {v:V(v) for v in s.names}
def seedof(*a): return zlib.crc32('|'.join(map(str,a)).encode())
def prune(m,d,at):
    """drop terms contributing less than 1e-4 of the target's spread (same rule as stage 1-2)"""
    e,P,y,n=d.tr; env=dict(e); keep=[]
    with np.errstate(all='ignore'):
        env.update({k:ev(x,e)*np.ones(n) for k,x in at.items()})
        for t,w in zip(m['terms'],m['coef']):
            if np.abs(w*(P@(ev(t,env)*np.ones(n)))).max()>1e-4*y.std(): keep.append((t,w))
    return dict(terms=[t for t,_ in keep],coef=np.array([w for _,w in keep]))
def run(name,at,budget,seed,tag,hit=HIT,groups=None,seeds=(),cfg={}):
    """one search; ok = weak-form errors below hit AND right-hand side error <0.1% on wider initial conditions"""
    d=Data(SY[name],seed); set_seeds(seeds,list(at)); t=time.process_time(); m=evosearch(d,at,budget,seedof(name,seed,tag),groups,cfg=dict(CFG,**cfg,**({'mode':1} if groups else {})),hit=hit); t=time.process_time()-t
    p=prune(m,d,at); o=ood(p,d,at) if p['terms'] else 9.
    return dict(sys=name,seed=seed,tag=tag,hit=m['hit'],ood=o,ok=bool(m['hit']>0 and o<1e-3),val=m['val'],tr=m['tr'],evals=m['evals'],bad=m['bad'],dup=m['dup'],cpu=t,terms=p['terms'],raw=[subst(x,at) for x in p['terms']],eq=eqs(p)[:400])
def controls(own,s,draw,env,real):
    """E2: mirror each constructed variable: same grammar, size within 1 node, same number of raw variables drawn from the raw variables the
    constructed set uses, same std (constant factor), |z-mean|<=6 std; not affinely equivalent to raw/real/constructed/already drawn."""
    r=np.random.default_rng([draw,seedof(s.name)]); n=len(next(iter(env.values()))); f=lambda e:ev(e,env)*np.ones(n)
    pool=sorted({v for e in own.values() for v in names_in(e)}); seen=[env[v] for v in s.names]+[f(e) for e in list(real)+list(own.values())]; g=core.Grammar({v:V(v) for v in pool},p_leaf=.35); out={}
    for k,e in own.items():
        s0=f(e).std(); nv=len(names_in(e)); sz=size(e)
        while True:
            x=g.sample(r)
            if abs(size(x)-sz)>1 or len(names_in(x))!=nv: continue
            with np.errstate(all='ignore'): z=f(x)
            if not np.isfinite(z).all() or z.std()<1e-3 or abs(z-z.mean()).max()>6*z.std(): continue
            if max(abs(np.corrcoef(z,w)[0,1]) for w in seen)>.999: continue
            break
        seen.append(z); out[f'z{len(out)}']=('mul',('c',float(s0/z.std())),x)
    return out

def short_atoms(s):
    """every difference, sum and product of two raw variables: the shortest binary expressions of the grammar, no learning"""
    n=s.names; return {f'b{i}':e for i,e in enumerate([(o,V(a),V(b)) for o in ('sub','add','mul') for i,a in enumerate(n) for b in n[i+1:]])}
