"""Draw the laws of the fair-solver experiment with the two existing generators, unchanged. usage: gen8.py SEED OUTDIR NBLOCKS PER   (no search)
fac.json = gen7 blocks;  s4.json = PER laws per stage-4 type (first 15 training = 5 sets of 3, the rest test)."""
import sys,json,time; S,D,NB,PER=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); sys.argv=sys.argv[:1]
import numpy as np; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../src/factorial'); import gen7
from multiprocessing import Pool
a,b=[int(x) for x in np.random.default_rng([S,8]).integers(1,2**31,2)]
def s4(fam):
    from gen_laws import generate; import gen_laws; keep=gen_laws.Z; gen_laws.Z={fam:keep[fam]}
    return [(s.name,f,fs) for s,f,fs in generate(PER,[b,list(keep).index(fam)])]
if __name__=='__main__':
    t=time.time()
    with Pool(4) as Q:
        j=[Q.apply_async(s4,(f,)) for f in('chain','central','phase')]; P=gen7.pool(); B=[]
        for x in Q.imap_unordered(gen7.block,[(a,i,P) for i in range(NB)],chunksize=1): B.append(x); print('block',x[0],round(time.time()-t),flush=True)
        json.dump(sorted(B,key=lambda x:x[0]),open(D+'/fac.json','w')); json.dump(sum((x.get() for x in j),[]),open(D+'/s4.json','w'))
    print('done',round(time.time()-t))
