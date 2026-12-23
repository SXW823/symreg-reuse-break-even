"""Not part of the lock, chosen after the fact. usage: post7.py LAWS.json DIR"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from analyze7 import *
G=[b for b in BL if has('S2',b)]; print('S2 families in which variables were built:',len(G)); BL_=BL
for arm in('rawbest','self'): line(f'S2 with variables: own vs {arm} + C/3',[diff(arm,'S2',b) for b in G]); line(f'S2 with variables: own vs {arm}, cost ignored',[diff(arm,'S2',b,m=None) for b in G]); line(f'S2 without variables: own vs {arm}, cost ignored',[diff(arm,'S2',b,m=None) for b in BL if b not in G])
for m in(3,6,12,24,48,96,None): line(f'S2 with variables: own vs self + C/{m}',[diff('self','S2',b,m=m) for b in G])
for q in('S1','S2'): print(q,'cost ignored, low to high budget: own minus self by budget',{int(g):round(100*(np.mean([hit(q,b,i,'own')<=g for b in BL for i in(3,4,5)])-np.mean([hit(q,b,i,'self')<=g for b in BL for i in(3,4,5)]))) for g in LOW})
for j in'12': line(f'(own-rawbest) shared minus not shared, {j} variable(s), C/3',[diff('rawbest','S'+j,b)-diff('rawbest','U'+j,b) for b in BL])
