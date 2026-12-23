"""Bootstrapped variable construction. Rounds of growing budget; after each round the library is rebuilt from the equations that have
converged (weak-form NMSE < 1e-11 on training AND validation windows - no access to the true law). Unsolved systems are retried with
raw variables + the current library variables of their own family. Every evaluation is counted."""
from s4lib import *; from screen import screen
ROUNDS=(12500,25000,50000,100000); LATE=(200000,)   # late rounds only for families that still have no variable
def tjob(a):
    n,at,B,seed,tag=a; r=run(n,at,B,seed,tag); r['conv']=r['hit']>0; return r   # 'conv' uses data only; 'ok'/'ood' are ignored here
SCREEN_AFTER=2; ACCEPT=-5.   # after this round, screen families without a variable; accept only if >=2 training systems reach NMSE<1e-5
def build(devs,rep,pmap,rounds=ROUNDS,late=LATE,log=None):
    prov={}; err={}; scr=[]
    solved={}; spent=0; fam={}; cpu=0.; lib={}; use={}; hist=[]
    for i,B in enumerate(rounds+late):
        todo=[n for n in devs if n not in solved and (i<len(rounds) or not use.get(SY[n].family))]
        if not todo: continue
        R=pmap(tjob,[(n,{**raw(SY[n]),**(family_vars(use,SY[n].family) or {f'w{j}':e for j,e in enumerate(prov.get(SY[n].family,[]))})},B,20000+100*rep+i,f'build{rep}.{i}') for n in todo])
        spent+=sum(r['evals'] for r in R); cpu+=sum(r['cpu'] for r in R)
        for r in R:
            f=SY[r['sys']].family; fam[f]=fam.get(f,0)+r['evals']
            err[r['sys']]=min(err.get(r['sys'],9e9),r['val'])
            if r['conv']: solved[r['sys']]=r['raw']
        if solved: lib,use,h=Corpus([(SY[n].family,SY[n].names,t) for n,t in solved.items()]).build()
        if i==SCREEN_AFTER:
            for f in dict.fromkeys(SY[n].family for n in devs):
                ss=sorted([n for n in devs if SY[n].family==f],key=lambda n:err[n])   # start with the best-fitted system
                if use.get(f) or len(ss)<2: continue
                o,c,n=screen(ss,SY[ss[0]].names,20000+100*rep+50,maxsize=5 if len(SY[ss[0]].names)<=4 else 3); spent+=c; fam[f]+=c; acc=sum(v<=ACCEPT for v in o[0][3])>=2
                if acc: prov[f]=[o[0][2]]
                scr.append(dict(family=f,cost=c,candidates=n,top=[(show(e),round(m,2),[round(x,2) for x in v]) for m,_,e,v in o[:5]],accepted=acc))
        hist.append(dict(round=i,budget=B,spent=spent,solved=sorted(solved),lib=[show(t) for t in lib.values()],vars={f:[show(e) for e in u.values()] for f,u in use.items()}))
        if log: log(hist[-1])
    return dict(rep=rep,fam_spent=fam,devs=list(devs),spent=spent,cpu=cpu,lib=list(lib.values()),vars={f:list(u.values()) for f,u in use.items()},hist=hist,screen=scr,solved_raw=solved,solved={n:[show(t) for t in ts] for n,ts in solved.items()})
EXTRA_TRAIN=['tr_cubic'] if 'easy' in sys.argv else []
def one(rep): return build(DEV+EXTRA_TRAIN,rep,lambda f,x:[f(y) for y in x])
if __name__=='__main__':
    from multiprocessing import Pool; t=time.time(); reps=range(*map(int,sys.argv[1].split('-')))
    with Pool(4) as P: B=P.map(one,reps,chunksize=1)
    pickle.dump(B,open(sys.argv[2],'wb')); print(round(time.time()-t),'s')
    for b in B:
        for h in b['hist']: print(b['rep'],h['round'],h['spent'],h['solved'],h['lib'],h['vars'] if h is b['hist'][-1] else '')
        print('  ',b['screen']); print('  ',b['fam_spent'],{k:v for k,v in b['solved'].items() if SY[k].family=='central'})
