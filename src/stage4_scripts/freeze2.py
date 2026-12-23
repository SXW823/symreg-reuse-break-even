"""Build and freeze the variable libraries (5 independent builds each). usage: freeze.py main|deep|cross OUT.pkl"""
import build2 as Bd; from build2 import *; from multiprocessing import Pool
def f(a):
    tag,rep,devs,late=a; return tag,Bd.build(devs,rep,lambda g,x:[g(y) for y in x],late=late)
if __name__=='__main__':
    plan,out=sys.argv[1:3]; t=time.time()
    if plan=='main': J=[('all',600+i,DEV,Bd.LATE) for i in range(5)]
    if plan=='deep': J=[('all',300+i,DEV,(200000,400000,800000,1600000)) for i in range(5)]
    if plan=='cross': J=[(g,400+10*k+i,[n for n in DEV if SY[n].family!=g],Bd.LATE) for k,g in enumerate(('chain','central','phase')) for i in range(5)]
    L={}
    with Pool(4) as P:
        for tag,b in P.map(f,J,chunksize=1): L.setdefault(tag,[]).append(b)
    pickle.dump(L,open(out,'wb')); json.dump({k:[{x:b[x] for x in ('rep','spent','fam_spent','cpu','hist','solved','screen')}|{'lib':[show(t) for t in b['lib']],'vars':{f:[show(e) for e in v] for f,v in b['vars'].items()}} for b in v] for k,v in L.items()},open(out.replace('.pkl','.json'),'w'),indent=1,ensure_ascii=False)
    for k,v in L.items():
        for b in v: print(k,b['rep'],b['spent'],b['fam_spent'],[show(t) for t in b['lib']],{f:[show(e) for e in x] for f,x in b['vars'].items()})
    print(round(time.time()-t),'s')
