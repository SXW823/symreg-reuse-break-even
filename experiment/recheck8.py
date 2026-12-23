"""Independent recomputation of the main numbers; shares no code with analyze8.py. usage: recheck8.py DIR"""
import json,sys,itertools,math,random,statistics as st
D=sys.argv[1]; runs={}
for l in open(D+'/runs.jsonl'):
    r=json.loads(l); runs[(r['sys'],r['arm'],r['set'])]=r
laws={}
for n,f,_ in json.load(open(D+'/s4.json')): laws.setdefault(f,[]).append(n)
CAP=256000
def spent(r):
    e=r['hit'] if (r['ok'] and r['exact'] and r['hit']<CAP) else CAP
    return max(e,min(r['fcost'],CAP))
def build(names):
    t=0
    for n in names:
        r=runs[(n,'alone','')]; e=r['hit'] if (r['ok'] and r['exact'] and r['hit']<CAP) else CAP; t+=max(e,r['fcost'])
    return t
rows={}
for g in('S1','S2','U1','U2'):
    rows[g]=[]
    for b in range(24):
        B=build([f'{g}b{b}_{i}' for i in range(3)]); c=[f'{g}b{b}_{i}' for i in(3,4,5)]
        rows[g].append((B,sum(spent(runs[(n,'alone','')]) for n in c)/3,sum(spent(runs[(n,'reuse',f'{g}b{b}')]) for n in c)/3,sum(spent(runs[(n,'rawbest','')]) for n in c)/3))
for f,L in laws.items():
    B=sum(build(L[3*k:3*k+3]) for k in range(5))/5
    rows[f]=[(B,spent(runs[(n,'alone','')]),sum(spent(runs[(n,'reuse',f'{f}{k}')]) for k in range(5))/5,spent(runs[(n,'rawbest','')])) for n in L[15:]]
def perm(d):
    # exact by meet in the middle: all sums of each half, counted with bisect
    import bisect
    h=len(d)//2; A=[sum(s*x for s,x in zip(p,d[:h])) for p in itertools.product((1,-1),repeat=h)]; B=sorted(sum(s*x for s,x in zip(p,d[h:])) for p in itertools.product((1,-1),repeat=len(d)-h))
    T=abs(sum(d))-1e-6; return sum(bisect.bisect_right(B,-T-a)+len(B)-bisect.bisect_left(B,T-a) for a in A)/2**len(d)
sv={g:[r[1]-r[2] for r in rows[g]] for g in rows}
s=[(a+b)/2 for a,b in zip(sv['S1'],sv['S2'])]; u=[(a+b)/2 for a,b in zip(sv['U1'],sv['U2'])]; d=[a-b for a,b in zip(s,u)]
print('primary 1 %.0f p=%.5f | primary 2 %.0f p=%.5f'%(st.mean(s),perm(s),st.mean(d),perm(d)))
random.seed(5)
for g,R in rows.items():
    for nm,c in(('alone',1),('ordinary',3)):
        m=[st.mean(r[i] for r in R) for i in range(4)]; sav=m[c]-m[2]; N=m[0]/sav if sav>0 else math.inf; bs=[]
        for _ in range(4000):
            q=random.choices(R,k=len(R)); x=sum(r[c]-r[2] for r in q); bs.append(sum(r[0] for r in q)/x if x>0 else math.inf)
        bs.sort(); print(f'{g:8s}{nm:9s} C_b {m[0]:8.0f} control {m[c]:8.0f} reuse {m[2]:8.0f} saving {sav:+8.0f} N* {N:.1f} [{bs[100]:.1f},{bs[3899]:.1f}]')
