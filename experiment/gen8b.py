"""Amendment 1: finish gen8.py after its crash. Same seed, same generator, same random stream; writes only s4.json (fac.json is complete and kept).
Only change: a candidate law whose force divides by zero in the stability pre-check is rejected (as the written rule 'no pole' demands) instead of stopping the program."""
import sys,json,time; S,D,PER=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); sys.argv=sys.argv[:1]
import numpy as np; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../src/factorial'); import gen7
from multiprocessing import Pool
a,b=[int(x) for x in np.random.default_rng([S,8]).integers(1,2**31,2)]
def s4(fam):
    import gen_laws as G; keep=G.Z; G.Z={fam:keep[fam]}; st=G.stable
    def stable(s):
        try: return st(s)
        except ZeroDivisionError: print('rejected: pole at a visited point',fam,flush=True); return False
    G.stable=stable
    return [(s.name,f,fs) for s,f,fs in G.generate(PER,[b,list(keep).index(fam)])]
if __name__=='__main__':
    t=time.time()
    with Pool(3) as Q: L=sum(Q.map(s4,('chain','central','phase'),chunksize=1),[])
    json.dump(L,open(D+'/s4.json','w')); print('done',len(L),round(time.time()-t))
