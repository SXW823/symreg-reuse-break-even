"""Not part of the lock. Sensitivity analyses named before the results were seen, plus descriptions. usage: post6.py DIR"""
import io,contextlib,sys
with contextlib.redirect_stdout(io.StringIO()): from analyze6 import *
def block(title,sel):
    print('\n'+title); own=value('own2',None,sel=sel); p=max([comp('own2 vs '+a,own,W(a,sel=sel)) for a in MAIN]); g=max([comp('own2 vs '+a,own,W(a,sel=sel)) for a in GATE]); print(f'  primary p = {p:.4f}, second step p = {g:.4f}')
same={'goodwin_1','sir_1','rosenzweig_1'}; lin={'climate_1','pendulum_2','laser_1'}
print('complete permutations',full); block('A. without the 3 laws that have the same form as a round-1 law',lambda i:i[1] not in same); block('B. also without the 3 laws whose target equation is linear',lambda i:i[1] not in same|lin)
v=lambda i:bool(LIB[i[0],i[2]]['new']['vars']); block('C. (chosen after the fact) only splits in which variables were built',v)
print('\nD. description'); n=len(I); s={i:[r for r in R if r['sys']==i[1] and r['split']==i[2] and r['arm']=='self'][0] for i in I}
print(f'  instances {n}; with own variables {sum(map(v,I))}; self solved by the solver alone {sum(bool(x.get("solver")) for x in s.values())}')
c=[x['evals'] for x in s.values() if x.get('solver')]; print('  cost of a solver-only success: median',int(np.median(c)),'max',max(c)); print('  mean construction cost',{k:int(np.mean([b[k]['spent'] for b in LIB.values()])) for k in('new','old')},'splits with a variable',{'new':sum(bool(b['new']['vars']) for b in LIB.values()),'old':sum(bool(b['old']['vars'].get(k[0])) for k,b in LIB.items())},'of',len(LIB))
A={a:value(a,None) for a in('raw','rawbest','own2','own1','warm2','short','self')}; print('  laws no arm solves within 256k:',[k[1] for k in LAWS if max(A[a][k] for a in A)==0]); print('  laws only own2 solves:',[k[1] for k in LAWS if A['own2'][k]>0 and max(A[a][k] for a in A if a!='own2')==0]); print('  laws only self solves:',[k[1] for k in LAWS if A['self'][k]>0 and max(A[a][k] for a in A if a!='self')==0])
