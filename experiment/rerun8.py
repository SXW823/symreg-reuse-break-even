"""Re-run a random sample of stored runs with the locked program and compare. usage: rerun8.py DIR N"""
import sys,json,random; D,K=sys.argv[1],int(sys.argv[2]); sys.argv=['run8.py','reuse','1675355987',D]
src=open('run8.py').read().split("if __name__=='__main__':")[0]; exec(compile(src,'run8.py','exec'))
from multiprocessing import Pool
if __name__=='__main__':
    R=[json.loads(l) for l in open(D+'/runs.jsonl')]; A={(r['sys'],r['arm'],r['set']):r for r in R}; TR={s:tr for g,s,tr,te in SETS}
    pick=random.SystemRandom().sample([r for r in R if r['wall']<25],K); J=[(r['sys'],r['arm'],r['set'],library([A[m,'alone',''] for m in TR[r['set']]]) if r['arm']=='reuse' else ()) for r in pick]
    with Pool(4) as P: X=P.map(job,J,chunksize=1)
    bad=0
    for r,x in zip(pick,X):
        x=json.loads(json.dumps(x,default=float)); same=all(x[k]==r[k] for k in('hit','ok','exact','fcost','raw','z')); bad+=not same; print(r['sys'],r['arm'],r['set'],r['hit'],x['hit'],'same' if same else 'DIFFERENT')
    print(K-bad,'of',K,'identical')
