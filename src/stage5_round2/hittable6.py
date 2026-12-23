"""Not part of the lock, no search: can the TRUE law reach the success threshold on the test data actually used? usage: hittable6.py SEED DIR"""
from run6 import *
from fam6 import TERMS
def f(a):
    n,sp,sd=a
    try: r=resid(SY[n],TERMS[n],sd); return a,bool(max(r[:2])<1e-16),float(max(r[:2]))
    except RuntimeError: return a,False,9.
if __name__=='__main__':
    J=[(n,q['split'],q['seed']) for q in plan(int(sys.argv[1])) for n in q['test']]
    with Pool(4) as P: R=P.map(f,J,chunksize=8)
    json.dump(R,open(sys.argv[2]+'/hittable6.json','w')); bad={}
    for a,ok,v in R:
        if not ok: bad.setdefault(a[0],[]).append(f'{a[1]}:{v:.0e}')
    print(len(R),'test data sets, unsolvable even with the true law:',sum(map(len,bad.values())),bad)
