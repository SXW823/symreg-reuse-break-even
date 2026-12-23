"""Not part of the lock, chosen after the fact: the round-2 comparisons again, counting only runs that recovered the law itself (exact.json). usage: post6b.py DIR"""
import io,contextlib,sys
with contextlib.redirect_stdout(io.StringIO()): from analyze6 import *
import analyze6 as A6
X={(a,c,b):e for a,b,c,e,_ in json.load(open(D+'/exact.json'))}
for k in T:
    for a in T[k]:
        if np.isfinite(T[k][a]) and not X[k[0],k[1],a]: T[k][a]=np.inf
print('success = the law itself, not an accurate approximation'); own=value('own2',None); p=max([comp('own2 vs '+a,own,W(a)) for a in MAIN]); g=max([comp('own2 vs '+a,own,W(a)) for a in GATE]); print(f'  primary p = {p:.4f}, second step p = {g:.4f}')
print('  cost ignored'); [comp('own2 vs '+a,own,value(a,None)) for a in MAIN+GATE]; print('  self vs rawbest'); comp('self vs rawbest',value('self',None),value('rawbest',None))
print('  mean success',{a:round(np.mean([v for v in value(a,None).values()]),3) for a in MAIN+GATE+('own2','own1')})
