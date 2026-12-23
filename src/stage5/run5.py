"""Stage 5 runs; resumable, stops by itself after SECONDS so that one call stays under 10 minutes. Call again until it prints ALL DONE.
usage: run5.py plan|build|main|sec SEED OUTDIR [SECONDS]
Every random choice (train/test splits, builder repetition numbers, data and search seeds, E2 draws) follows from SEED, which was drawn separately after
this file was locked.   DEV5=1 replaces the new families by round-2 laws of stage 4 (pipeline test only)."""
from arms5 import *
import build2 as BD
from multiprocessing import Pool
PERMS=2; NTRAIN=2; KE2=3; GMAX=600000; RAWMAX=1300000
if os.environ.get('DEV5'):
    from gen_laws import make
    tup=lambda e:tuple(tup(x) if isinstance(x,list) else x for x in e); GROUP={}
    for nm,f,fs in json.load(open(H5+'/s4/laws_round2.json')):
        if len(GROUP.setdefault(f,[]))<5: SY[nm]=make(nm,f,[(tup(a),c) for a,c in fs]); GROUP[f].append(nm)
    SECG={}
else: GROUP=json.load(open(H5+'/laws5.json')); SECG=SEC
def plan(S):
    """list of instances: family, split id, two training laws, test laws, builder number, seed used for data and search of the test laws, library number"""
    r=np.random.default_rng([S,5]); out=[]
    for f,L in {**GROUP,**SECG}.items():
        for p in range(PERMS):
            o=[L[i] for i in r.permutation(len(L))]
            for i in range(len(L)):
                tr=[o[(i+j)%len(L)] for j in range(NTRAIN)]; out.append(dict(fam=f,split=f'{p}.{i}',train=tr,test=[n for n in o if n not in tr],lib4=(p*len(L)+i)%5,main=f in GROUP))
    reps=r.choice(np.arange(1000,10000),len(out),replace=False); sd=r.choice(np.arange(10000,100000),len(out),replace=False); dr=r.choice(np.arange(1000,1000000),len(out),replace=False)
    for q,a,b,c in zip(out,reps,sd,dr): q.update(rep=int(a),seed=int(b),draw=int(c)*10)
    return out
def build_one(a):
    q,d=a; p=f"{d}/lib_{q['fam']}_{q['split']}.pkl"
    if not os.path.exists(p):
        b=BD.build(q['train'],q['rep'],lambda f,x:[f(y) for y in x]); pickle.dump(b,open(p+'.tmp','wb')); os.replace(p+'.tmp',p)
    return q
L4=pickle.load(open(H5+'/s4/results/libs2.pkl','rb'))['all']
def jobs(q,d):
    b=pickle.load(open(f"{d}/lib_{q['fam']}_{q['split']}.pkl",'rb')); J=[]
    for n in q['test']:
        s=SY[n]; w=raw(s); own={f'w{j}':e for j,e in enumerate(b['vars'].get(s.family,[]))}; x=bindings(dict(enumerate(L4[q['lib4']]['lib'])),s.names)
        sol=tuple(dict.fromkeys(t for ts in b['solved_raw'].values() for t in ts if t[0]!='c' and size(t)<=14))
        J+=[(n,'raw',w,GMAX,()),(n,'rawbest',w,RAWMAX,()),(n,'hand',{**w,**s.useful},GMAX,()),(n,'short',{**w,**short_atoms(s)},GMAX,()),(n,'screen',w,GMAX,()),(n,'cross',{**w,**x},GMAX,())]
        if own: J.append((n,'own',{**w,**own},GMAX,()))
        if sol: J.append((n,'warm',w,GMAX,sol))
        J+=[(n,f'E2x_{k}',('E2',w,x,q['draw']+k),GMAX,()) for k in range(KE2)]+([(n,f'E2o_{k}',('E2',w,own,q['draw']+5+k),GMAX,()) for k in range(KE2)] if own else [])
    return [(q['split'],q['seed'])+j for j in J]
def job(a):
    sp,seed,n,ar,at,B,sol=a
    if type(at) is tuple: _,w,v,dr=at; at={**w,**controls5(v,SY[n],dr,s4lib.Data(SY[n],99).tr[0],SY[n].useful.values())}
    r=arm(n,ar,at,B,seed,sol); r.update(split=sp,fam=SY[n].family)
    if ar.startswith('E2'): r['vars']=[show(e) for k,e in at.items() if k[0]=='z']
    return r
if __name__=='__main__':
    what,S,d=sys.argv[1],int(sys.argv[2]),sys.argv[3]; lim=float(sys.argv[4]) if len(sys.argv)>4 else 540; t=time.time(); os.makedirs(d,exist_ok=True); Q=plan(S); json.dump(Q,open(d+'/plan.json','w'),indent=0)
    if what=='plan': [print(q) for q in Q]; sys.exit()
    P=Pool(4)
    if what=='build':
        todo=[q for q in Q if not os.path.exists(f"{d}/lib_{q['fam']}_{q['split']}.pkl")]; k=0
        for q in P.imap_unordered(build_one,[(q,d) for q in todo]):
            k+=1; b=pickle.load(open(f"{d}/lib_{q['fam']}_{q['split']}.pkl",'rb')); print(q['fam'],q['split'],q['train'],'spent',b['spent'],'solved',len(b['solved']),[show(e) for e in b['vars'].get(q['fam'],[])],flush=True)
            if time.time()-t>lim: P.terminate(); break
        print('ALL DONE' if k==len(todo) else f'{len(todo)-k} left',round(time.time()-t),'s'); os._exit(0)
    out=f'{d}/{what}.jsonl'; done={(r['sys'],r['arm'],r['split']) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    J=[j for q in Q if q['main']==(what=='main') for j in jobs(q,d) if (j[2],j[3],j[0]) not in done]
    J=[J[i] for i in np.random.default_rng(0).permutation(len(J))]; print(len(J),'runs to do',flush=True); k=0   # order is random so that a stop does not favour an arm
    with open(out,'a') as f:
        for r in P.imap_unordered(job,J,chunksize=1):
            f.write(json.dumps(r)+'\n'); f.flush(); k+=1
            if time.time()-t>lim: P.terminate(); break
    print('ALL DONE' if k==len(J) else f'{len(J)-k} left',round(time.time()-t),'s'); os._exit(0)
