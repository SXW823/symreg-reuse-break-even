"""Not part of the lock, no search, planned after seeing the results. A run counts as a success when its predictions are right (NMSE<1e-16 and <0.1% on wider starts).
Some successes are very accurate approximations and not the law itself. Test for the law itself: at 400 points stretched far beyond the data (each raw variable of a wide start
times exp(U(-1,1))), the true right-hand side must lie in the span of the recovered terms (relative squared residual < 1e-21 with refitted coefficients; chosen from the empty gap 1e-22 to 1e-19 in the round-2 distribution).
usage: exact.py 1|2 SEED DIR -> exact.json: [law, arm, split, exact, residual]"""
import sys; RD,S,D=sys.argv[1],int(sys.argv[2]),sys.argv[3]
if RD=='1': from run5 import *
else: from run6 import *
import warnings; warnings.filterwarnings('ignore')
E0={k:UN[k] for k in('exp','sqrt','sq','inv','neg','sin','cos')}; E0['__builtins__']={}; E0['abs']=np.abs
def one(a):
    j,r=a; s=SY[r['sys']]; at=j[4]; g=np.random.default_rng(5); X=[]
    for _ in range(400): X.append(np.asarray(s.ic(g,True),float))
    X=np.array(X)*np.exp(g.uniform(-1,1,(400,len(X[0])))); env={n:X[:,i] for i,n in enumerate(s.names)}
    if RD=='1' and len(s.names)>X.shape[1]: env[s.names[-1]]=g.uniform(-1,1,400)
    if type(at) is tuple: _,w,v,dr=at; at={**w,**(controls5(v,s,dr,s4lib.Data(s,99).tr[0],s.useful.values()) if RD=='1' else controls5(v,s,dr,s4lib.Data(s,99).tr[0],()))}
    e=dict(env)
    for k,x in at.items(): e[k]=ev(x,env)*np.ones(400)
    for i,t in enumerate(r.get('screen_vars') or []): e[f'w{i}']=eval(t,E0,env)*np.ones(400)
    y=s.truth(env)*np.ones(400); C=[np.ones(400)]
    for t in r['eq'].split(' + '): C.append(eval(t.split('*',1)[1],E0,e)*np.ones(400))
    ok=np.isfinite(y)&np.all([np.isfinite(c)&(abs(c)<1e60) for c in C],0)
    if ok.sum()<40: return r['sys'],r['arm'],r['split'],None,9.
    A=np.stack(C,1)[ok]; A=A/(np.linalg.norm(A,axis=0)+1e-300); z=y[ok]; w=np.linalg.lstsq(A,z,rcond=1e-13)[0]; q=float(((A@w-z)**2).mean()/z.var()); return r['sys'],r['arm'],r['split'],bool(q<1e-21),q
if __name__=='__main__':
    R={(r['sys'],r['arm'],r['split']):r for r in map(json.loads,open(D+'/main.jsonl')) if r['ok']}; Q=[q for q in json.load(open(D+'/plan.json')) if q.get('main',True)]
    J=[(j,R[j[2],j[3],j[0]]) for q in Q for j in jobs(q,D) if (j[2],j[3],j[0]) in R]
    with Pool(4) as P: o=P.map(one,J,chunksize=8)
    json.dump(o,open(D+'/exact.json','w')); import collections; print(len(o),'successes; law itself',sum(x[3] is True for x in o),'approximation',sum(x[3] is False for x in o),'undecided',sum(x[3] is None for x in o))
    print('residuals of exact ones, max',max(x[4] for x in o if x[3]),'; of the others, min',min([x[4] for x in o if x[3] is False],default=None)); c=collections.Counter(x[0] for x in o); b=collections.Counter(x[0] for x in o if not x[3]); print('laws with approximations:',{k:f'{v}/{c[k]}' for k,v in b.most_common()}); a=collections.Counter(x[1].split('_')[0] for x in o); b=collections.Counter(x[1].split('_')[0] for x in o if not x[3]); print('by arm:',{k:f'{b[k]}/{a[k]}' for k in a})
    print('decades of the residual:',sorted(collections.Counter(int(np.floor(np.log10(max(x[4],1e-40)))) for x in o).items()))
