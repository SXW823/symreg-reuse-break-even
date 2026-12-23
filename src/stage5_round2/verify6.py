"""Not part of the lock. Repeats 60 random recorded runs of round 2 and compares cost and equation. usage: verify6.py DIR SEED"""
from run6 import *
D,S=sys.argv[1],int(sys.argv[2])
if __name__=='__main__':
    R={(r['sys'],r['arm'],r['split']):r for r in map(json.loads,open(D+'/main.jsonl'))}; J=[j for q in plan(S) for j in jobs(q,D)]; J=[j for j in J if (j[2],j[3],j[0]) in R]; r=np.random.default_rng(2)
    with Pool(4) as P: o=P.map(job,[J[i] for i in r.choice(len(J),60,replace=False)],chunksize=1)
    print('recorded',len(R),'repeated runs identical:',sum((R[x['sys'],x['arm'],x['split']]['hit'],R[x['sys'],x['arm'],x['split']]['eq'])==(x['hit'],x['eq']) for x in o),'/ 60')
