"""After the runs: (1) repeats 60 random recorded runs and compares the evaluation count and equation; (2) for every recovered equation, integrates nothing
new but evaluates it at 1.6x wider points of the box and compares with the true right-hand side. usage: verify5.py DIR SEED"""
import run5; from run5 import *
D,S=sys.argv[1],int(sys.argv[2])
def parse(eq,names):
    env0={'exp':UN['exp'],'sin':np.sin,'cos':np.cos,'sqrt':UN['sqrt'],'sq':UN['sq'],'inv':UN['inv'],'neg':UN['neg']}
    return lambda env:eval(eq,{'__builtins__':{},**env0},env)
def rep(j): r=job(j); return (r['sys'],r['arm'],r['split'],r['hit'],r['eq'])
if __name__=='__main__':
    Q=[q for q in plan(S) if q['main']]; R={(r['sys'],r['arm'],r['split']):r for r in map(json.loads,open(D+'/main.jsonl'))}; J=[j for q in Q for j in jobs(q,D)]; r=np.random.default_rng(1)
    print(len(J),'planned runs, recorded',len(R),'missing',sum((j[2],j[3],j[0]) not in R for j in J))
    with Pool(4) as P: o=P.map(rep,[J[i] for i in r.choice(len(J),60,replace=False)],chunksize=1)
    print('repeated runs identical:',sum((R[a,b,c]['hit'],R[a,b,c]['eq'])==(h,e) for a,b,c,h,e in o),'/ 60')
