"""Identifiability and integration only; no search is run here. Writes spans.json (time span per law) and laws5.json (laws kept).
Rule (fixed before any search): for each law the longest T in 5, 2.5, 1.25, ... (dt=T/250) at which, for data seeds 190-192, the true terms refitted to the
data reproduce training and validation windows to NMSE<1e-17 (the search calls a law found at 1e-16), the condition number is <1e4 and the error on the wide
initial conditions is <1e-5. A law that passes at no T is dropped. Every true term must fit the 14-node cap and a law may have at most 5 terms + constant."""
import signal,fam5; from fam5 import *; from multiprocessing import Pool
TS=[5/2**k for k in range(6)]
def chk(a):
    fam,i,T=a; nm=f'{fam}_{i+1}'; fam5.define({nm:T}); _,s,ts=FAM[fam][i]
    def al(*_): raise TimeoutError
    signal.signal(signal.SIGALRM,al); signal.alarm(20)
    try: r=np.max([resid(s,ts,sd) for sd in (190,191,192)],0).tolist()
    except (RuntimeError,TimeoutError) as ex: return nm,T,False,type(ex).__name__,max(map(size,ts)),len(ts)
    finally: signal.alarm(0)
    return nm,T,bool(r[0]<1e-17 and r[1]<1e-17 and r[2]<1e4 and r[3]<1e-5),' '.join(f'{z:.0e}' for z in r),max(map(size,ts)),len(ts)
if __name__=='__main__':
    t=time.time(); span={}; laws={}
    with Pool(4) as P: R=P.map(chk,[(f,i,T) for f in MAIN for i in range(5) for T in TS],chunksize=1)
    for f in MAIN:
        for i in range(5):
            nm=f'{f}_{i+1}'; q=[r for r in R if r[0]==nm]; ok=[r for r in q if r[2] and r[4]<=14 and r[5]<=5]
            if ok: span[nm]=ok[0][1]; laws.setdefault(f,[]).append(nm)
            print(nm,'T =',ok[0][1] if ok else 'DROPPED','| val/train NMSE, cond, wide error:',ok[0][3] if ok else '','| longest term',q[0][4],'terms',q[0][5],'| failed longer:',[(r[1],r[3]) for r in q if not ok or r[1]>ok[0][1]])
    json.dump(span,open('spans.json','w'),indent=0); json.dump(laws,open('laws5.json','w')); print(sum(map(len,laws.values())),'laws,',round(time.time()-t),'s')
