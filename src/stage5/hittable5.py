"""Check after the runs, no search: can the TRUE law reach the success threshold (NMSE<1e-16 on training and validation windows) on the data actually used?
usage: hittable5.py SEED DIR -> hittable5.json. Instances where it cannot are unsolvable for every arm."""
from run5 import *
TERMS={nm:ts for f in FAM for nm,_,ts in FAM[f]}
def f(a):
    kind,n,sp,sd=a
    try: r=resid(SY[n],TERMS[n],sd); return a,bool(max(r[:2])<1e-16),max(r[:2])
    except RuntimeError: return a,False,9.
if __name__=='__main__':
    Q=[q for q in plan(int(sys.argv[1])) if q['main']]; J=[('test',n,q['split'],q['seed']) for q in Q for n in q['test']]+[('train',n,q['split'],20000+100*q['rep']+i) for q in Q for n in q['train'] for i in range(5)]
    with Pool(4) as P: R=P.map(f,J,chunksize=8)
    json.dump([(a,ok,v) for a,ok,v in R],open(sys.argv[2]+'/hittable5.json','w'))
    for k in ('test','train'):
        S=[(a,ok,v) for a,ok,v in R if a[0]==k]; bad={}
        for a,ok,v in S:
            if not ok: bad.setdefault(a[1],[]).append(f'{v:.0e}')
        print(k,len(S),'data sets, unsolvable',sum(map(len,bad.values())),bad)
