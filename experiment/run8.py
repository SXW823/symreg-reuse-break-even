"""Runs of the fair-solver experiment. Resumable. usage: run8.py solo|reuse SEED DIR [SECONDS]
solo : S* without a library on every law (training and test), and tuned ordinary search on the test laws.
reuse: S* with the library of the training set on the test laws. Library = all distinct variables S* accepted on the 3 training laws (a decision from data only),
       most frequent first, then shortest. Same data seed and search seed as the solo run of the same law."""
import sys; what,S,D=sys.argv[1],int(sys.argv[2]),sys.argv[3]; LIM=float(sys.argv[4]) if len(sys.argv)>4 else 540; sys.argv=sys.argv[:1]
from sstar import *; import os,collections,warnings; warnings.filterwarnings('ignore'); from multiprocessing import Pool
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../src/factorial'); import gen7; from gen_laws import make as make4
B=1000000; F=gen7.load(D+'/fac.json'); SETS=[]   # (group, set, training laws, test laws)
for g,L in F.items(): SETS.append((g[:2],g,L[:3],L[3:]))
L4=collections.defaultdict(list)
for nm,fam,fs in json.load(open(D+'/s4.json')): SY[nm]=make4(nm,fam,[(gen7.tup(f),c) for f,c in fs]); L4[fam].append(nm)
for f,L in L4.items(): SETS+=[(f,f'{f}{i}',L[3*i:3*i+3],L[15:]) for i in range(5)]
blk=lambda n:n.split('b')[1].split('_')[0] if '_' in n else n      # laws of one block share the data seed, as in the factorial study
def seedlaw(n): return 10000+int(np.random.default_rng([S,zlib.crc32((('fac' if '_' in n else 's4')+blk(n)).encode())]).integers(90000))
def exact(s,terms):
    g=np.random.default_rng(5); X=np.array([np.asarray(s.ic(g,True),float) for _ in range(400)]); X=X*np.exp(g.uniform(-1,1,X.shape)); env={n:X[:,i] for i,n in enumerate(s.names)}; y=s.truth(env)*np.ones(400)
    with np.errstate(all='ignore'): C=[np.ones(400)]+[ev(t,env)*np.ones(400) for t in terms]
    ok=np.isfinite(y)&np.all([np.isfinite(c)&(abs(c)<1e60) for c in C],0)
    if ok.sum()<40: return False,9.
    A=np.stack(C,1)[ok]; A=A/(np.linalg.norm(A,axis=0)+1e-300); z=y[ok]; w=np.linalg.lstsq(A,z,rcond=1e-13)[0]; q=float(((A@w-z)**2).mean()/z.var()); return q<1e-21,q
def job(a):
    n,arm,sid,lib=a; t=time.time(); sd=seedlaw(n)
    if arm=='rawbest': r=run(n,raw(SY[n]),B,sd,'rawbest',cfg=RAWCFG); x=dict(hit=r['hit'] if r['ok'] else -1,ok=bool(r['ok']),raw=r['raw'],fcost=0,how='',fit=0.,z=[],zz=[])
    else: x=solve_law(n,sd,B,lib)
    e,q=exact(SY[n],x['raw']) if x['ok'] else (False,None); x.update(sys=n,arm=arm,set=sid,exact=bool(e),span=q,wall=round(time.time()-t,1)); return x
def library(rs):
    c=collections.Counter(gen7.tup(z) for r in rs for z in r['zz']); return tuple(sorted(c,key=lambda z:(-c[z],size(z),repr(z))))
if __name__=='__main__':
    t=time.time(); out=f'{D}/runs.jsonl'; R={(r['sys'],r['arm'],r['set']):r for r in map(json.loads,open(out))} if os.path.exists(out) else {}
    if what=='solo': J=[(n,a,'',()) for g,s,tr,te in SETS for n in tr+te for a in(('alone','rawbest') if n in te else ('alone',))]
    else: J=[(n,'reuse',s,library([R[m,'alone',''] for m in tr])) for g,s,tr,te in SETS for n in te]
    J=[j for j in dict.fromkeys(J) if j[:3] not in R]; print(len(J),'runs',flush=True); k=0; P=Pool(4)
    with open(out,'a') as h:
        for x in P.imap_unordered(job,J,chunksize=1):
            h.write(json.dumps(x,default=float)+'\n'); h.flush(); k+=1
            if time.time()-t>LIM: break
    print('ALL DONE' if k==len(J) else f'{len(J)-k} left',round(time.time()-t),flush=True); os._exit(0)
