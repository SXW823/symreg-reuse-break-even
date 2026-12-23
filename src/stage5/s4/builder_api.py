"""Callable, resumable front end to the FROZEN stage-4 builder (build2.py is imported unchanged).

    from builder_api import build_library, family_atoms, cross_atoms
    lib  = build_library(systems, rep=700, cache='results/build_700')   # systems: list of core.System objects
    own  = family_atoms(lib, 'newfam')          # variables built for that family: name -> raw expression
    xfer = cross_atoms(lib, ['x','y','u'])      # templates bound to every combination of another family's raw variables

Only trajectories, s.names, s.family and s.target are used; s.truth and s.useful do not influence the library
(s.truth is evaluated for the 'ood' score, which the builder ignores). Call from under  if __name__ == '__main__'."""
import os, sys, pickle, hashlib, multiprocessing as mp
# seeded/evosearch.py recompiles libsearch.so (-march=native) when it looks older than search.cpp, e.g. after a plain cp. A recompiled
# program rounds differently in the last bit, so the same seed gives a different search. Keep the shipped, hash-checked program instead.
SO=os.path.join(os.path.dirname(os.path.abspath(__file__)),'seeded','libsearch.so'); SHIPPED='52ca93fe8de6769234b7f24f7215cc7944a7ecb06a1feb2edefd9ae5c2cfe793'
def is_shipped():
    try:
        with open(SO,'rb') as f: return hashlib.sha256(f.read()).hexdigest()==SHIPPED
    except OSError: return False
if is_shipped(): os.utime(SO)
else: print('warning: seeded/libsearch.so is not the shipped program; results are valid but will not match the frozen libraries',file=sys.stderr)
import build2 as B
from s4lib import SY, V, show, bindings, names_in
def _key(*a): return hashlib.sha256(repr(a).encode()).hexdigest()[:24]
def _load(p):
    try:
        with open(p,'rb') as f: return pickle.load(f)
    except (OSError,EOFError,pickle.UnpicklingError): return None
def _save(p,x):
    with open(p+'.tmp','wb') as f: pickle.dump(x,f)
    os.replace(p+'.tmp',p)
def _job(a):
    d,job=a; p=os.path.join(d,'run_'+_key(job)+'.pkl'); r=_load(p)
    if r is None: r=B.tjob(job); _save(p,r)
    return r
def build_library(systems, rep, cache, workers=4, log=print):
    """One independent build. Every finished search is stored in `cache`; after an interruption call again with the same arguments.
    Use one cache directory per (systems, rep). Returns dict: lib (templates), vars (family -> raw expressions), spent, fam_spent, cpu, hist, screen, solved."""
    names=[s.name for s in systems]
    if len(set(names))!=len(names): raise ValueError('system names must be unique')
    fams={}
    for s in systems: fams.setdefault(s.family,[]).append(list(s.names))
    for f,v in fams.items():
        if any(x!=v[0] for x in v): raise ValueError(f'all systems of family {f} must share the same raw variable names')
        if len(v)<2: log(f'warning: family {f} has one training system; the screening step needs at least two')
    os.makedirs(cache,exist_ok=True); sig=[(s.name,s.family,tuple(s.names),s.target) for s in systems]; old=_load(cache+'/signature.pkl')
    if old is None: _save(cache+'/signature.pkl',(sig,rep))
    elif old!=(sig,rep): raise ValueError('this cache belongs to other systems or another rep')
    for s in systems: SY[s.name]=s                      # register before the workers are forked
    orig=B.screen
    def screen(ss,nm,seed,maxsize=5,**k):
        p=f"{cache}/screen_{_key(ss,nm,seed,maxsize)}.pkl"; r=_load(p)
        if r is None: r=orig(ss,nm,seed,maxsize=maxsize,**k); _save(p,r)
        return r
    B.screen=screen
    try:
        with mp.get_context('fork').Pool(workers) as P:
            b=B.build(names,rep,lambda f,x:P.map(_job,[(cache,j) for j in x],chunksize=1),
                      log=lambda h:log(f"round {h['round']}: spent {h['spent']}, solved {h['solved']}, variables {h['vars']}"))
    finally: B.screen=orig
    _save(cache+'/library.pkl',b); return b
def family_atoms(b,family): return {f'w{i}':e for i,e in enumerate(b['vars'].get(family,[]))}
def cross_atoms(b,names): return bindings(dict(enumerate(b['lib'])),list(names))
