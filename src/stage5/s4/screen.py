"""Variable-first search (version 2 of the construction), used only for a family that still has no variable after the normal rounds.
Enumerate expressions of the raw variables from short to long; a candidate z is good if generic functions of z (each unary operator of the
grammar, alone or times one raw variable) explain the derivatives of SEVERAL training systems at once. Uses data only.
Cost: a least-squares fit with k columns is charged k^2/36 evaluations (a normal candidate equation has at most 6 columns)."""
from s4lib import *
from core import UN,BI
def enum(names,maxsize):
    """distinct non-trivial expressions by size (numerically de-duplicated up to affine change); constants excluded"""
    env={n:np.random.default_rng([7,i]).uniform(-1.5,1.5,NP) for i,n in enumerate(names)}; seen={affkey(env[n]) for n in names}; by={1:[V(n) for n in names]}; val={V(n):env[n] for n in names}
    ex_seen={exact(v) for v in env.values()}
    for s in range(2,maxsize+1):
        by[s]=[]; C=[((u,a),lambda u=u,a=a:UN[u](val[a])) for a in by[s-1] for u in UN if u!='neg']
        for i in range(1,s-1):
            for a in by[i]:
                for b in by[s-1-i]:
                    for o in BI:
                        if o!='sub' and repr(a)>repr(b): continue
                        C.append(((o,a,b),lambda o=o,a=a,b=b:BI[o](val[a],val[b])))
        for e,f in C:
            with np.errstate(all='ignore'): v=f()*np.ones(NP)
            if not np.isfinite(v).all() or abs(v).max()>1e6 or v.std()<1e-6: continue
            k=exact(v)
            if k in ex_seen: continue
            ex_seen.add(k); val[e]=v; by[s].append(e); a=affkey(v)
            if a not in seen and len(names_in(e))>1: seen.add(a); yield e
FN=[u for u in UN if u!='neg']
class Screen:
    def __init__(s,name,seed):
        s.d=Data(SY[name],seed); s.names=SY[name].names; s.base=s.cols([]); s.b0=s.fit(s.base)
    def cols(s,zs):
        out=[]
        for env,P,y,n in (s.d.tr,s.d.va):
            R=[np.ones(n)]+[env[v] for v in s.names]; F=list(R)
            with np.errstate(all='ignore'):
                for z in zs:
                    zv=ev(z,env)*np.ones(n); G=[zv]+[UN[u](zv) for u in FN]; F+=[g*r for g in G for r in R]
            A=np.stack(F,1); out.append((A,P,y))
        ok=np.isfinite(out[0][0]).all(0)&np.isfinite(out[1][0]).all(0)&(np.abs(np.nan_to_num(out[0][0])).max(0)<1e6)&(np.abs(np.nan_to_num(out[1][0])).max(0)<1e6)
        return [(P@np.where(ok,np.nan_to_num(A),0.),y) for A,P,y in out]
    def fit(s,X):
        (A,y),(B,z)=X; sc=np.linalg.norm(A,axis=0); sc[sc==0]=1; w=np.linalg.lstsq(A/sc,y,rcond=1e-8)[0]; s.k=A.shape[1]; return float(np.log10(((B/sc@w-z)**2).mean()/z.var()+1e-16))
    def score(s,z): return s.fit(s.cols([z]))
def screen(systems,names,seed,maxsize=5,keep=40,log=None):
    """stage a: every candidate on the first system; stage b: the best `keep` on all systems. returns ranked list and the cost"""
    S=[Screen(n,seed) for n in systems]; r=[]; cost=0.
    for e in enum(names,maxsize): r.append((S[0].score(e),size(e),e)); cost+=S[0].k**2/36
    r.sort(key=lambda t:t[:2]); out=[]
    for a,sz,e in r[:keep]:
        v=[a]+[s.score(e) for s in S[1:]]; cost+=(len(S)-1)*S[0].k**2/36; out.append((float(np.mean(np.minimum(v,0))),sz,e,v))
    out.sort(key=lambda t:t[:2]); return out,int(cost),len(r)
def screen_one(name,seed,top=2):
    """control: the same enumeration run directly on ONE new law, no learning. Stops at the first z with NMSE<1e-5; otherwise keeps the best `top`."""
    S=Screen(name,seed); r=[]; cost=0.; nm=SY[name].names
    for e in enum(nm,5 if len(nm)<=4 else 3):
        v=S.score(e); r.append((v,size(e),e)); cost+=S.k**2/36
        if v<=-5: return [e],int(cost),True
    r.sort(key=lambda t:t[:2]); return [e for _,_,e in r[:top]],int(cost),False
if __name__=='__main__':
    for fam,ss in (('central',['kepler','softened','expwell']),('central',['softened','expwell','kepler']),('central',['expwell','kepler','softened'])):
        t=time.time(); o,c,n=screen(ss,SY[ss[0]].names,70); print(ss,'cands',n,'cost',c,round(time.time()-t,1),'s')
        for m,sz,e,v in o[:6]: print('   %.2f'%m,show(e),np.round(v,1))
