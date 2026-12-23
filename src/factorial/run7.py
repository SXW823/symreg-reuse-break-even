"""Factorial experiment, runs. Resumable. usage: run7.py build|main LAWS.json SEED DIR [SECONDS]
Builder: the frozen stage-4 procedure (build2.build), 3 training laws, cost C shared by the 3 test laws. Every arm works on the target budget 4k ... 256k; arms other
than own get C/3 more. A run counts only if it recovers the law itself (exact(): the true right-hand side lies in the span of the recovered terms far outside the data)."""
from gen7 import *; import build2 as OLD
import warnings; warnings.filterwarnings('ignore')
TOP=256000; NTR=3; ARMS=('raw','rawbest','E2','self','own')
def exact(s,raw_terms):
    g=np.random.default_rng(5); X=np.array([s.ic(g,True) for _ in range(400)])*np.exp(g.uniform(-1,1,(400,4))); env={n:X[:,i] for i,n in enumerate(s.names)}; y=s.truth(env)*np.ones(400)
    with np.errstate(all='ignore'): C=[np.ones(400)]+[ev(t,env)*np.ones(400) for t in raw_terms]
    ok=np.isfinite(y)&np.all([np.isfinite(c)&(abs(c)<1e60) for c in C],0)
    if ok.sum()<40: return False,9.
    A=np.stack(C,1)[ok]; A=A/(np.linalg.norm(A,axis=0)+1e-300); z=y[ok]; w=np.linalg.lstsq(A,z,rcond=1e-13)[0]; q=float(((A@w-z)**2).mean()/z.var()); return q<1e-21,q
def search(n,arm,at,B,seed,c0=0):
    r=run(n,at,int(B),seed,arm,cfg=RAWCFG if arm=='rawbest' or(arm=='self' and len(at)==4) else {}); e,q=exact(SY[n],r['raw']) if r['ok'] else (False,None)
    return dict(hit=r['hit']+c0 if r['hit']>0 else -1,ok=bool(r['ok']),exact=bool(e),span=q,ood=r['ood'],evals=r['evals'],cpu=round(r['cpu'],2),eq=r['eq'][:250],how='search')
def self_(n,B,seed):
    """strongest per-law control, nothing learned: locked round-2 solver; if it fails, enumeration able to find two hidden variables at once (screen_two); its variables are
    used when they fit to NMSE<1e-5 (the builder's own acceptance level), otherwise ordinary search with the tuned configuration. All costs are charged."""
    r=solve(n,seed,cap=15000,maxsize=5); c=int(r['cost'])
    if r['terms']:
        e,q=exact(SY[n],r['terms'])
        if e: return dict(hit=c,ok=True,exact=True,span=q,evals=c,cpu=0.,eq=' + '.join(show(t) for t in r['terms'])[:250],how='solver')
    zs,c2,v=screen_two(n,seed); c+=c2; w=raw(SY[n]); good=v<=-5
    x=search(n,'self',{**w,**({f'w{i}':e for i,e in enumerate(zs)} if good else {})},max(B-c,1000),seed,c); x.update(how='enumeration' if good else 'search',screen=[show(z) for z in zs],fit=round(v,1),c0=c); return x
def lib(d,f): return pickle.load(open(f'{d}/lib_{f}.pkl','rb'))
def build_one(a):
    f,rep,d=a; p=f'{d}/lib_{f}.pkl'
    if not os.path.exists(p): t=time.time(); b=OLD.build(FAMS[f][:NTR],rep,lambda g,x:[g(y) for y in x]); b['wall']=time.time()-t; pickle.dump(b,open(p+'.tmp','wb')); os.replace(p+'.tmp',p)
    return f
def job(a):
    n,f,arm,seed,draw,d=a; b=lib(d,f); own={f'w{j}':e for j,e in enumerate(b['vars'].get(f,[]))}; B=TOP+(0 if arm=='own' else math.ceil(b['spent']/(len(FAMS[f])-NTR))); s=SY[n]; w=raw(s); t=time.time()
    if arm=='own': x=search(n,arm,{**w,**own},B,seed)
    elif arm=='E2': x=search(n,arm,{**w,**controls5(own,s,draw,s4lib.Data(s,99).tr[0],())},B,seed)
    elif arm=='self': x=self_(n,B,seed)
    else: x=search(n,arm,w,B,seed)
    x.update(sys=n,fam=f,arm=arm,wall=round(time.time()-t,1)); return x
if __name__=='__main__':
    what,laws,S,d=sys.argv[1:5]; lim=float(sys.argv[5]) if len(sys.argv)>5 else 540; FAMS=load(laws); os.makedirs(d,exist_ok=True); r=np.random.default_rng([int(S),77]); t=time.time(); k=0
    bl=sorted({f[2:] for f in FAMS},key=lambda x:int(x[1:])); rep=dict(zip(bl,r.choice(np.arange(10000,100000),len(bl),replace=False).tolist())); sd=dict(zip(bl,r.choice(np.arange(10000,100000),len(bl),replace=False).tolist())); dr=dict(zip(FAMS,(10*r.choice(np.arange(1000,1000000),len(FAMS),replace=False)).tolist()))
    # all four cells of a block share the numbers that fix training and test data; the order of work goes block by block so that a stop leaves complete blocks
    F=[c+b for b in bl for c in CELLS]; P=Pool(4)
    if what=='build':
        J=[(f,rep[f[2:]],d) for f in F if not os.path.exists(f'{d}/lib_{f}.pkl')]
        for f in P.imap_unordered(build_one,J):
            k+=1; b=lib(d,f); print(f,'cost',b['spent'],'solved',len(b['solved']),'vars',[show(e) for e in b['vars'].get(f,[])],round(b['wall']),'s',flush=True)
            if time.time()-t>lim: break
    else:
        out=f'{d}/main.jsonl'; done={(x['sys'],x['arm']) for x in map(json.loads,open(out))} if os.path.exists(out) else set(); J=[]
        for f in F:
            own=bool(lib(d,f)['vars'].get(f))
            J+=[(n,f,a,sd[f[2:]],dr[f]+i,d) for i,n in enumerate(FAMS[f][NTR:]) for a in ARMS if (own or a not in('own','E2')) and (n,a) not in done]   # no variable: own and E2 are the raw run
        print(len(J),'runs',flush=True)
        with open(out,'a') as h:
            for x in P.imap_unordered(job,J,chunksize=1):
                h.write(json.dumps(x)+'\n'); h.flush(); k+=1
                if time.time()-t>lim: break
    print('ALL DONE' if k==len(J) else f'{len(J)-k} left',round(time.time()-t),'s',flush=True); os._exit(0)
