"""Amendment 1 (after the lock, before any test search): check5.py only tried three data seeds and missed that for five laws most starting points diverge.
Same ladder and same criteria as check5.py plus one more: none of 60 ordinary and 60 wide starting points may be rejected. Only spans.json changes."""
from accept5 import *; from check5 import chk,TS
def f(nm):
    fam,i=nm.rsplit('_',1); o=[]
    for T in [T for T in TS if T<=SPAN[nm]]:
        c=chk((fam,int(i)-1,T)); r=rate((nm,T,60)); o.append((T,c[2],c[3],r[2]))
        if c[2] and max(r[2])==0: return nm,T,o
    return nm,None,o
if __name__=='__main__':
    old=json.load(open('spans.json')); new={}
    with Pool(4) as P:
        for nm,T,o in P.imap(f,old,chunksize=1):
            new[nm]=T
            if T!=old[nm]: print(nm,old[nm],'->',T,o,flush=True)
    assert all(new.values()); json.dump(new,open('spans.json','w'),indent=0); print(sum(new[k]!=old[k] for k in old),'laws changed')
