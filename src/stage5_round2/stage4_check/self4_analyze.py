"""After the fact: own (stage 4 round 2) against self (round-2 solver on each law) and three arms of main2.jsonl. Unit = law, value = mean success over 4k ... 256k, 5 seeds.
usage: self4_analyze.py STAGE4DIR SELF4.jsonl SCREEN4.jsonl  (screen = stage-4 control, one variable at a time; screen2 = stage-5 round-1 control, up to two variables at once)"""
import json,pickle,sys; import numpy as np
sys.path.insert(0,sys.argv[1]); from s4lib import *
A,F,F2=sys.argv[1:4]; LAW={x[0]:x[1] for x in json.load(open(A+'/laws_round2.json'))}; C=np.array([b['spent'] for b in pickle.load(open(A+'/results/libs2.pkl','rb'))['all']],float); G=[4000*2**k for k in range(7)]
R=[json.loads(l) for l in open(A+'/results/main2.jsonl')]+[json.loads(l) for l in open(F)]+[json.loads(l) for l in open(F2)]
def value(arm,TH,off,grid=G):
    o={}
    for r in R:
        if r['arm']==arm: i=r['seed']-500; x=r['hit'] if r['ok'] and r['ood']<TH else np.inf; o.setdefault(r['sys'],{})[i]=np.mean([x<=b+off*C[i] for b in grid])
    raw={(r['sys'],r['seed']-500):r['hit'] if r['ok'] and r['ood']<TH else np.inf for r in R if r['arm']=='raw'}
    return {n:np.mean([o.get(n,{}).get(i,np.mean([raw[n,i]<=b+off*C[i] for b in grid])) for i in range(5)]) for n in LAW}
def perm(d,B=100000): s=np.random.default_rng(0).choice([-1,1],(B,len(d))); return (1+(abs((s*d).mean(1))>=abs(d.mean())-1e-12).sum())/(B+1)
def comp(nm,a,b,f=None):
    d=100*np.array([a[n]-b[n] for n in LAW if f in(None,LAW[n])]); q=np.random.default_rng(1); lo,hi=np.percentile(d[q.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5]); print(f'  {nm:34s}{d.mean():+6.1f} [{lo:+6.1f},{hi:+6.1f}] p={perm(d):.5f}  {(d>1e-9).sum()}/{(d<-1e-9).sum()}/{(abs(d)<=1e-9).sum()}')
assert sum(r['arm']=='self' for r in R)==180
for TH in (1e-3,1e-7):
    print(f'\nwide-range error < {TH:g}'); own=value('own',TH,0); S={a:value(a,TH,1/36) for a in('self','screen2','rawbest','screen')}; hand=value('hand',TH,0); s0=value('self',TH,0)
    for a in S: comp(f'own vs {a} + C/36',own,S[a])
    comp('own vs self, construction free',own,s0); comp('own vs self + C (one law pays)',own,value('self',TH,1)); comp('own vs screen2, construction free',own,value('screen2',TH,0)); comp('own vs screen2 + C (one law pays)',own,value('screen2',TH,1)); comp('own vs hand',own,hand); comp('self vs rawbest',s0,value('rawbest',TH,0)); comp('self vs screen',s0,value('screen',TH,0)); comp('self vs hand',s0,hand)
    for f in('chain','central','phase'): comp(f'{f}: own vs self + C/36',own,S['self'],f)
    for f in('chain','central','phase'): comp(f'{f}: own vs screen2 + C/36',own,S['screen2'],f)
    print('  mean success',{a:round(float(np.mean(list(value(a,TH,0).values()))),3) for a in('own','self','screen2','hand','warm','short','screen','rawbest','raw')})
x=[r for r in R if r['arm']=='self']; print('\nself by family: solved by the solver alone / recovered at all / runs, median solver cost')
for f in('chain','central','phase'): y=[r for r in x if r['fam']==f]; print('  ',f,sum(r['solver'] for r in y),sum(r['ok'] for r in y),len(y),int(np.median([r['hit'] if r['solver'] else r['screen_cost'] for r in y])),'laws solved by the solver:',sorted({r['sys'] for r in y if r['solver']}))
print('screen2 by family: recovered / runs, median enumeration cost')
for f in('chain','central','phase'): y=[r for r in R if r['arm']=='screen2' and r['fam']==f]; print('  ',f,sum(r['ok'] for r in y),len(y),int(np.median([r['screen_cost'] for r in y])),'enumeration found an exact fit (<1e-11):',sum(r['screen_fit']<=-11 for r in y))
