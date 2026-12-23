"""Validation runs. usage: validate.py PLAN(main|deep|cross) LIBS.pkl OUT.jsonl   resumable; one JSON line per run"""
from build import *; from multiprocessing import Pool
VSYS=VAL+EXTRA; SEEDS=(100,101,102,103,104); GMAX=200000; RAWMAX=int(os.environ.get('RAWMAX',2000000))
# rawbest = raw variables with the configuration that was best for raw-only search in stage 1-2
def job(a):
    n,arm,at,B,sd,seeds=a; r=run(n,at,B,sd,arm,seeds=seeds,cfg=dict(tour=3,lam=.01) if arm=='rawbest' else {}); r.update(arm=arm,fam=SY[n].family,natoms=len(at)); r.pop('raw'); r['terms']=[show(t) for t in r['terms']]; r['curve']=None; return r
def jobs(plan,L,systems):
    J=[]
    for n in systems:
        s=SY[n]; w=raw(s); env=None
        for i,sd in enumerate(SEEDS):
            b=L[(s.family if plan=='cross' else 'all')][i]; own={f'w{j}':e for j,e in enumerate(b['vars'].get(s.family,[]))}
            if plan=='cross': own=bindings({k:t for k,t in enumerate(b['lib'])},s.names); J.append((n,'cross',{**w,**own},GMAX,sd,())); continue
            if own: J.append((n,'own' if plan=='main' else 'own_'+plan,{**w,**own},GMAX,sd,()))
            if plan!='main': continue
            J.append((n,'raw',w,RAWMAX,sd,())); J.append((n,'rawbest',w,RAWMAX,sd,())); J.append((n,'hand',{**w,**s.useful},GMAX,sd,()))
            J.append((n,'short',{**w,**short_atoms(s)},GMAX,sd,()))
            sol=[t for m,ts in b['solved_raw'].items() if SY[m].family==s.family for t in ts if t[0]!='c' and size(t)<=14]
            if sol: J.append((n,'warm',w,GMAX,sd,tuple(dict.fromkeys(sol))))
            if own:
                if env is None: env=Data(s,99).tr[0]
                for k in range(5): J.append((n,f'E2_{k}',{**w,**controls(own,s,1000*i+k,env,s.useful.values())},GMAX,sd,()))
    return J
if __name__=='__main__':
    plan,lib,out=sys.argv[1:4]; systems=sys.argv[4].split(',') if len(sys.argv)>4 else VSYS; L=pickle.load(open(lib,'rb')); J=jobs(plan,L,systems); done=set()
    if os.path.exists(out): done={(r['sys'],r['arm'],r['seed']) for r in map(json.loads,open(out))}
    J=[j for j in J if (j[0],j[1],j[4]) not in done]; J.sort(key=lambda j:-j[3]); t=time.time(); print(len(J),'runs',flush=True)
    with Pool(4) as P, open(out,'a') as f:
        for r in P.imap_unordered(job,J,chunksize=1): f.write(json.dumps(r)+'\n'); f.flush()
    print('done',round(time.time()-t),'s')
