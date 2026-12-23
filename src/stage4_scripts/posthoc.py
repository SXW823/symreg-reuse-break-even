"""Round 2, exploratory checks done after seeing the results. usage: posthoc.py far|cap PART"""
from validate2 import *
def simplify_far(m,d,at,tol):
    """copied from stage1-2/run.py: drop unneeded terms, refit, compare with the truth on states scaled by 1.6"""
    def cols(D,T):
        e,P,y,n=D; env=dict(e); env.update({k:ev(x,e)*np.ones(n) for k,x in at.items()}); return P@np.stack([ev(t,env)*np.ones(n) for t in T],1),y
    with np.errstate(all='ignore'):
        T=list(m['terms']); A,y=cols(d.tr,T); B,z=cols(d.va,T); idx=list(range(len(T)))
        def err(ix): w=np.linalg.lstsq(A[:,ix],y,rcond=1e-13)[0]; return max(((y-A[:,ix]@w)**2).sum()/((y-y.mean())**2).sum(),((z-B[:,ix]@w)**2).sum()/((z-z.mean())**2).sum()),w
        while len(idx)>1:
            e,i=min((err([j for j in idx if j!=i])[0],i) for i in idx)
            if e>=tol: break
            idx.remove(i)
        w=err(idx)[1]; env={k:1.6*v for k,v in d.te_env.items()}; n=len(d.te_y); tr=d.sys.truth(env); env.update({k:ev(x,env)*np.ones(n) for k,x in at.items()})
        return float(min(9,np.sqrt(np.nan_to_num((sum(c*ev(T[i],env) for c,i in zip(w,idx))-tr)**2,nan=1e9,posinf=1e9).mean()/(tr**2).mean())))
def farjob(a):
    (n,arm,at,B,sd,seeds),hit=a; c0=0
    if arm=='screen': zs,c0,_=screen_one(n,sd); at={**at,**{f'w{i}':e for i,e in enumerate(zs)}}
    d=Data(SY[n],sd); set_seeds(seeds,list(at)); m=evosearch(d,at,hit-c0,seedof(n,sd,arm),cfg=dict(CFG,**(dict(tour=3,lam=.01) if arm=='rawbest' else {})),hit=HIT)
    return dict(sys=n,arm=arm,seed=sd,same=bool(m['hit']+c0==hit),far=simplify_far(m,d,at,HIT) if m['hit']>0 else 9.)
def capjob(a):
    n,arm,at,B,sd,seeds=a; base=arm[:-2]; r=run(n,at,300000,sd,arm,seeds=seeds,cfg=dict(maxsize=24,**(dict(tour=3,lam=.01) if base=='rawbest' else {}))); r['arm']=arm; r.pop('raw'); r['terms']=[show(t) for t in r['terms']]; return r
if __name__=='__main__':
    L=pickle.load(open('results/libs2.pkl','rb')); J=jobs('main',L,VSYS); out=f'results/posthoc_{sys.argv[1]}.jsonl'; done=set()
    if os.path.exists(out): done={(r['sys'],r['arm'],r['seed']) for r in map(json.loads,open(out))}
    if sys.argv[1]=='far':
        H_={(r['sys'],r['arm'],r['seed']):r['hit'] for r in map(json.loads,open('results/main2.jsonl')) if r['hit']>0}; W=[(j,H_[j[0],j[1],j[4]]) for j in J if (j[0],j[1],j[4]) in H_ and (j[0],j[1],j[4]) not in done]; W.sort(key=lambda w:-w[1]); f=farjob
    else:
        W=[(j[0],j[1]+'24',j[2],j[3],j[4],j[5]) for j in J if j[1] in('warm','rawbest')]; W=[w for w in W if (w[0],w[1],w[4]) not in done]; f=capjob
    t=time.time(); print(len(W),'runs',flush=True)
    with Pool(4) as P, open(out,'a') as g:
        for r in P.imap_unordered(f,W,chunksize=1): g.write(json.dumps(r)+'\n'); g.flush()
    print('done',round(time.time()-t),'s')
