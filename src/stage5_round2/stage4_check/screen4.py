"""After-the-fact test: the locked round-1 control `screen` (arms5.screen_two, able to find two variables at once, unchanged)
on the 36 laws of stage 4 round 2, seeds 500-504, same data, 300k budget and success rule as stage4/results/main2.jsonl. Resumable. usage: self4.py OUT.jsonl [SECONDS]"""
import run6; from run6 import *; from gen_laws import make
run6.GMAX=300000; ROOT=s4lib.H
def tup(e): return tuple(tup(x) if isinstance(x,list) else x for x in e)
LAWS=[]
for nm,fam,fs in json.load(open(ROOT+'/laws_round2.json')): SY[nm]=make(nm,fam,[(tup(f),c) for f,c in fs]); LAWS.append(nm)
def go(a): r=arm(a[0],'screen',raw(SY[a[0]]),300000,a[1]); r['arm']='screen2'; r['fam']=SY[a[0]].family; return r
if __name__=='__main__':
    out=sys.argv[1]; lim=float(sys.argv[2]) if len(sys.argv)>2 else 540; t=time.time(); done={(r['sys'],r['seed']) for r in map(json.loads,open(out))} if os.path.exists(out) else set(); J=[(n,s) for n in LAWS for s in range(500,505) if (n,s) not in done]; print(len(J),'to do',{f:len(SY[n].names) for n in LAWS for f in [SY[n].family]},flush=True); k=0
    P=Pool(4)
    with open(out,'a') as f:
        for r in P.imap_unordered(go,J,chunksize=1):
            f.write(json.dumps(r)+'\n'); f.flush(); k+=1
            if time.time()-t>lim: break
    print('ALL DONE' if k==len(J) else f'{len(J)-k} left',round(time.time()-t)); os._exit(0)
