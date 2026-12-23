"""Round 2 runs; resumable, stops after SECONDS. usage: run6.py plan|build|main SEED DIR [SECONDS]
Families come from fam6.py (written after this file was locked). All random choices follow from SEED. Permutation 0 is run completely before permutation 1;
analyze6.py uses every permutation that is complete, so running out of time shortens the study by a rule that does not look at results.
DEV6=1 uses the round-1 families instead (pipeline test)."""
from build_v2 import *
import build2 as OLD
from multiprocessing import Pool
PERMS=int(os.environ.get('PERMS6',2)); NTRAIN=2; KE2=2; GMAX=600000; RAWMAX=1300000
if os.environ.get('DEV6'): GROUP6=json.load(open(H5+'/laws5.json'))
else:
    import fam6; GROUP6=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/laws6.json'))
def plan(S):
    r=np.random.default_rng([S,6]); out=[]
    for p in range(PERMS):
        for f,L in GROUP6.items():
            if len(L)<=NTRAIN: continue
            o=[L[i] for i in r.permutation(len(L))]
            for i in range(len(L)):
                tr=[o[(i+j)%len(L)] for j in range(NTRAIN)]; out.append(dict(fam=f,perm=p,split=f'{p}.{i}',train=tr,test=[n for n in o if n not in tr]))
    reps=r.choice(np.arange(10000,100000),len(out),replace=False); sd=r.choice(np.arange(10000,100000),len(out),replace=False); dr=r.choice(np.arange(1000,1000000),len(out),replace=False)
    for q,a,b,c in zip(out,reps,sd,dr): q.update(rep=int(a),seed=int(b),draw=int(c)*10)
    return out
def path(q,d): return f"{d}/lib_{q['fam']}_{q['split']}.pkl"
def build_one(a):
    q,d=a; p=path(q,d)
    if not os.path.exists(p):
        new=build2(q['train'],q['rep']); old=OLD.build(q['train'],q['rep'],lambda f,x:[f(y) for y in x]); pickle.dump(dict(new=new,old=old),open(p+'.tmp','wb')); os.replace(p+'.tmp',p)
    return q
def jobs(q,d):
    b=pickle.load(open(path(q,d),'rb')); J=[]; new,old=b['new'],b['old']; ov=old['vars'].get(q['fam'],[]); sol=tuple(dict.fromkeys(t for ts in new['solved'].values() for t in ts if t[0]!='c' and size(t)<=14))
    for n in q['test']:
        s=SY[n]; w=raw(s); own={f'w{j}':e for j,e in enumerate(new['vars'])}
        J+=[(n,'raw',w,GMAX,()),(n,'rawbest',w,RAWMAX,()),(n,'short',{**w,**short_atoms(s)},GMAX,()),(n,'self',w,GMAX,())]
        if own: J.append((n,'own2',{**w,**own},GMAX,())); J+=[(n,f'E2_{k}',('E2',w,own,q['draw']+k),GMAX,()) for k in range(KE2)]
        if sol: J.append((n,'warm2',w,GMAX,sol))
        if ov: J.append((n,'own1',{**w,**{f'w{j}':e for j,e in enumerate(ov)}},GMAX,()))
    return [(q['split'],q['seed'])+j for j in J]
def run_self(n,seed):
    """control: the new solver applied to the test law itself, nothing learned from other laws. If it fails, the ordinary raw search continues at its cost."""
    t=time.process_time(); r=solve(n,seed,cap=CAP,maxsize=6 if len(SY[n].names)<=2 else 5); c=r['cost']
    if r['terms']:
        F=Fit(n,seed); a,b,w,*_=F.ls(r['terms']); m=dict(terms=[('c',1.)]+r['terms'],coef=w/(np.linalg.norm(np.stack([F.col(('c',1.))[0]]+[F.col(e)[0] for e in r['terms']],1),axis=0)+1e-300)); o=ood(m,F.d,raw(SY[n]))
        if max(a,b)<HIT and o<1e-3: return dict(sys=n,arm='self',seed=seed,hit=int(c),ok=True,ood=o,val=b,evals=int(c),bad=0.,dup=0.,cpu=round(time.process_time()-t,2),natoms=len(SY[n].names),eq=eqs(m),solver=True)
    x=arm(n,'self',raw(SY[n]),GMAX,seed); x['hit']+=int(c) if x['hit']>0 else 0; x.update(solver=False,screen_cost=int(c)); return x
def job(a):
    sp,seed,n,ar,at,B,sol=a
    if ar=='self': r=run_self(n,seed)
    else:
        if type(at) is tuple: _,w,v,dr=at; at={**w,**controls5(v,SY[n],dr,s4lib.Data(SY[n],99).tr[0],())}
        r=arm(n,ar,at,B,seed,sol)
        if ar[:2]=='E2': r['vars']=[show(e) for k,e in at.items() if k[0]=='z']
    r.update(split=sp,fam=SY[n].family); return r
if __name__=='__main__':
    what,S,d=sys.argv[1],int(sys.argv[2]),sys.argv[3]; lim=float(sys.argv[4]) if len(sys.argv)>4 else 540; t=time.time(); os.makedirs(d,exist_ok=True); Q=plan(S); json.dump(Q,open(d+'/plan.json','w'),indent=0)
    if what=='plan': [print(q) for q in Q]; sys.exit()
    P=Pool(4); k=0
    if what=='build':
        J=[(q,d) for q in Q if not os.path.exists(path(q,d))]
        for q in P.imap_unordered(build_one,J):
            k+=1; b=pickle.load(open(path(q,d),'rb')); print(q['fam'],q['split'],q['train'],'new',b['new']['spent'],len(b['new']['solved']),[show(e) for e in b['new']['vars']],'old',b['old']['spent'],len(b['old']['solved']),[show(e) for e in b['old']['vars'].get(q['fam'],[])],flush=True)
            if time.time()-t>lim: P.terminate(); break
    else:
        out=f'{d}/main.jsonl'; done={(r['sys'],r['arm'],r['split']) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); J=[]
        for p in range(PERMS):
            x=[j for q in Q if q['perm']==p for j in jobs(q,d) if (j[2],j[3],j[0]) not in done]; J+=[x[i] for i in np.random.default_rng(p).permutation(len(x))]
        print(len(J),'runs to do',flush=True)
        with open(out,'a') as f:
            for r in P.imap_unordered(job,J,chunksize=1):
                f.write(json.dumps(r)+'\n'); f.flush(); k+=1
                if time.time()-t>lim: P.terminate(); break
    print('ALL DONE' if k==len(J) else f'{len(J)-k} left',round(time.time()-t),'s',flush=True); os._exit(0)
