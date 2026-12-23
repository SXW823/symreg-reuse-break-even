"""Not part of the lock. Repeats 60 random recorded runs. usage: verify7.py LAWS.json SEED DIR"""
import run7; from run7 import *
laws,S,d=sys.argv[1:4]; run7.FAMS=F0=load(laws)
if __name__=='__main__':
    r=np.random.default_rng([int(S),77]); bl=sorted({f[2:] for f in F0},key=lambda x:int(x[1:])); r.choice(np.arange(10000,100000),len(bl),replace=False); sd=dict(zip(bl,r.choice(np.arange(10000,100000),len(bl),replace=False).tolist())); dr=dict(zip(F0,(10*r.choice(np.arange(1000,1000000),len(F0),replace=False)).tolist()))
    R=[json.loads(l) for l in open(d+'/main.jsonl')]; pick=[R[i] for i in np.random.default_rng(3).choice(len(R),60,replace=False)]
    with Pool(4) as P: o=P.map(run7.job,[(x['sys'],x['fam'],x['arm'],sd[x['fam'][2:]],dr[x['fam']]+int(x['sys'][-1])-3,d) for x in pick],chunksize=1)
    print('repeated runs identical:',sum((a['hit'],a['eq'],a['exact'])==(b['hit'],b['eq'],b['exact']) for a,b in zip(pick,o)),'/ 60')
