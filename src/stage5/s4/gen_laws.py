"""Round 2 validation laws: drawn by program, not chosen by hand. 12 per family, F(z)=c1 f1(z) [+ c2 f2(z)], f from the shared grammar.
Rejected: unstable; the same structure as z itself or as any earlier law of the family (development, round 1, already drawn) with other parameters;
any force with a kink or pole in the visited range; any term whose shortest raw form exceeds the 14-node cap of the search (so every arm can express every law); true law not identifiable.
usage: gen_laws.py SEED OUT.json  -- the seed for the validation laws was drawn separately after this file was locked."""
from s4lib import *; from extra_systems import chain2,central2,phase2
G=core.Grammar({'z':V('z')},p_leaf=.3); Z={'chain':np.linspace(-1.8,1.8,200),'central':np.linspace(.55,2.,200),'phase':np.linspace(-2.6,2.6,200)}
ZR={'chain':('sub',V('q1'),V('q2')),'phase':('sub',V('b'),V('a')),'central':('sqrt',('add',('sq',V('x')),('sq',V('y'))))}
def simp(e):
    if e[0] in 'vc': return e
    e=(e[0],)+tuple(simp(x) for x in e[1:]); return e[1][1] if e[0]=='sq' and e[1][0]=='sqrt' else e
def rawsize(f,fam): e=simp(subst(f,{'z':ZR[fam]})); return size(e)+(2 if fam=='central' else 0)
def fval(f,z):
    with np.errstate(all='ignore'): return ev(f,{'z':z})*np.ones_like(z)
def law(fam,r):
    fs=[]
    for i in range(1+int(r.random()<.5)):
        while True:
            f=G.sample(r)
            if 'z' in names_in(f) and 2<=size(f)<=5 and rawsize(f,fam)<=14:
                v=fval(f,Z[fam])
                if np.isfinite(v).all() and v.std()>.05 and abs(v).max()<30: break
        fs.append((f,float(round(r.choice([-1,1])*r.uniform(.4,1.4)/max(v.std(),.3),2))))
    return fs
def make(name,fam,fs):
    F=lambda z:sum(c*ev(f,{'z':z}) for f,c in fs)*np.ones_like(z)
    return {'chain':chain2,'central':central2,'phase':phase2}[fam](name,F)
def truth_terms(fam,fs):
    if fam=='central': return [('mul',V('x'),subst(f,{'z':V('rad')})) for f,_ in fs]
    return [subst(f,{'z':V(k)}) for f,_ in fs for k in (('r1','r2') if fam=='chain' else ('d1','d2'))]
def identifiable(s,ts):
    d=Data(s,190); o=[]
    for env,P,y,n in (d.tr,d.va):
        e=dict(env); e.update({k:ev(v,env)*np.ones(n) for k,v in s.useful.items()}); A,bad=core.features(ts+[('c',1.)],e,P,n); o.append((A,y))
        if bad.any(): return False
    (A,y),(B,z)=o; w=np.linalg.lstsq(A,y,rcond=None)[0]; return ((B@w-z)**2).mean()/z.var()<1e-17 and ((A@w-y)**2).mean()/y.var()<1e-17 and np.linalg.cond(A/np.linalg.norm(A,axis=0))<1e4
_e=np.exp
OLD={'chain':[[_e],[lambda z:_e(.5*z)],[lambda z:z,lambda z:z*z],[lambda z:z,lambda z:z**3],[np.sin],[_e,lambda z:_e(2*z)],[lambda z:z*_e(-z*z)],[lambda z:_e(-z)],[lambda z:np.sin(2*z)],[lambda z:z/(1+z*z)]],
 'central':[[lambda z:z**-3],[lambda z:z**-2],[lambda z:_e(-z)/z],[lambda z:1/z],[lambda z:0*z+1,lambda z:z],[lambda z:_e(-.5*z)],[lambda z:z**-4],[lambda z:_e(-z)],[lambda z:1/(1+z)],[lambda z:_e(-z*z)],[lambda z:z*z]],
 'phase':[[np.sin],[lambda z:np.sin(2*z)],[lambda z:z,lambda z:z**3],[lambda z:z*_e(-z*z)],[np.sin,lambda z:z**3],[np.cos],[np.sin,lambda z:np.sin(2*z)],[lambda z:z/(1+z*z)],[lambda z:z*np.cos(z)],[lambda z:z/np.sqrt(1+z*z)]]}
def inspan(v,feats,fam):
    """same structure with other parameters: v is a linear combination of an earlier law's functions (a constant is free for chain and phase, where it cancels or joins w0)"""
    A=np.stack(feats+([] if fam=='central' else [np.ones_like(v)]),1); w=np.linalg.lstsq(A,v,rcond=None)[0]; return np.linalg.norm(A@w-v)<1e-5*np.linalg.norm(v-v.mean())
def smooth(fam,fs):
    """no kink or pole inside the visited range (second difference on a fine grid bounded); non-smooth forces defeat the integrator"""
    a,b={'chain':(-4,4),'central':(.3,3.),'phase':(-4,4)}[fam]; h=1e-3; z=np.arange(a,b+h/2,h); v=sum(c*fval(f,z) for f,c in fs)
    return bool(np.isfinite(v).all() and abs(np.diff(v,2)/h**2).max()<2e3 and all(np.isfinite(fval(f,z)).all() and abs(np.diff(fval(f,z),2)/h**2).max()<2e3 for f,_ in fs))
def stable(s):
    """cheap pre-check with a loose integrator: 6 ordinary and 4 wide starts must all stay bounded"""
    r=np.random.default_rng(3); far=lambda t,y:50-abs(y).max(); far.terminal=True; cnt=[0]
    def f(t,y):
        cnt[0]+=1
        if cnt[0]>4000: raise RuntimeError
        return s.rhs(t,y)
    for i in range(10):
        cnt[0]=0
        try: z=precise._s(f,(0,s.T),s.ic(r,i>5),rtol=1e-5,atol=1e-5,events=far)
        except RuntimeError: return False
        if z.status!=0 or not np.isfinite(z.y).all(): return False
    return True
def generate(per=12,seed=0):
    t0=time.time(); out=[]; r=np.random.default_rng(seed)
    for fam in Z:
        k=0; seen=[[Z[fam]]]+[[g(Z[fam]) for g in o] for o in OLD[fam]]
        while k<per:
            fs=law(fam,r); v=sum(c*fval(f,Z[fam]) for f,c in fs)
            if v.std()<.1 or (len(fs)==2 and abs(np.corrcoef(fval(fs[0][0],Z[fam]),fval(fs[1][0],Z[fam]))[0,1])>.999): continue
            if any(inspan(v,o,fam) for o in seen): continue
            s=make(f'{fam[:2]}{k:02d}',fam,fs)
            if not smooth(fam,fs) or not stable(s): continue
            try: ok=identifiable(s,truth_terms(fam,fs)) and all(Data(s,sd) is not None for sd in (191,192))
            except RuntimeError: ok=False
            if not ok: continue
            seen.append([fval(f,Z[fam]) for f,_ in fs]); out.append((s,fam,fs)); k+=1; print(s.name,round(time.time()-t0),flush=True)
    return out
if __name__=='__main__':
    t=time.time(); L=generate(seed=int(sys.argv[1])); json.dump([(s.name,f,fs) for s,f,fs in L],open(sys.argv[2],'w'))
    for s,f,fs in L: print(s.name,' + '.join(f'{c}*{show(e)}' for e,c in fs),'rawsize',[rawsize(e,f) for e,_ in fs])
    print(round(time.time()-t),'s')
