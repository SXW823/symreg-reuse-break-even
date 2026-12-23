"""Round 2 validation runs. usage: validate2.py main LIBS.pkl OUT.jsonl   resumable; one JSON line per run"""
from build2 import *; from screen import screen_one; from multiprocessing import Pool; from gen_laws import make
LAWS=[]
for nm,fam,fs in json.load(open(H+'/laws_round2.json')):
    tup=lambda e:tuple(tup(x) if isinstance(x,list) else x for x in e)
    SY[nm]=make(nm,fam,[(tup(f),c) for f,c in fs]); LAWS.append(nm)
VSYS=LAWS; SEEDS=(500,501,502,503,504); GMAX=int(os.environ.get('GMAX',300000)); RAWMAX=int(os.environ.get('RAWMAX',1500000))
# rawbest = raw variables with the configuration that was best for raw-only search in stage 1-2
def job(a):
    n,arm,at,B,sd,seeds=a; c0=0; info={}
    if arm=='screen': zs,c0,acc=screen_one(n,sd); at={**at,**{f'w{i}':e for i,e in enumerate(zs)}}; info=dict(screen_cost=c0,screen_vars=[show(e) for e in zs],accepted=acc)
    r=run(n,at,B,sd,arm,seeds=seeds,cfg=dict(tour=3,lam=.01) if arm=='rawbest' else {}); r['hit']+=c0 if r['hit']>0 else 0; r.update(info); r.update(arm=arm,fam=SY[n].family,natoms=len(at)); r.pop('raw'); r['terms']=[show(t) for t in r['terms']]; r['curve']=None; return r
def jobs(plan,L,systems):
    J=[]
    for n in systems:
        s=SY[n]; w=raw(s); env=None
        for i,sd in enumerate(SEEDS):
            b=L[(s.family if plan=='cross' else 'all')][i]; own={f'w{j}':e for j,e in enumerate(b['vars'].get(s.family,[]))}
            if plan=='cross': own=bindings({k:t for k,t in enumerate(b['lib'])},s.names); J.append((n,'cross',{**w,**own},GMAX,sd,())); continue
            if own: J.append((n,'own' if plan=='main' else 'own_'+plan,{**w,**own},GMAX,sd,()))
            if plan!='main': continue
            J.append((n,'raw',w,GMAX,sd,())); J.append((n,'rawbest',w,RAWMAX,sd,())); J.append((n,'hand',{**w,**s.useful},GMAX,sd,()))
            J.append((n,'screen',w,GMAX,sd,())); J.append((n,'short',{**w,**short_atoms(s)},GMAX,sd,()))
            sol=[t for m,ts in b['solved_raw'].items() if SY[m].family==s.family for t in ts if t[0]!='c' and size(t)<=14]
            if sol: J.append((n,'warm',w,GMAX,sd,tuple(dict.fromkeys(sol))))
            if own and sol: J.append((n,'ownwarm',{**w,**own},GMAX,sd,tuple(dict.fromkeys(sol))))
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
