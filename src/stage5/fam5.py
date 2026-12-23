"""Stage 5 systems: the 8 blind-designed textbook families (FAMILIES_blind.md), 5 constitutive laws each, plus the 3 sealed families of
shared/systems.py as a secondary set. Nothing here was changed after looking at a search: only integration and identifiability were checked."""
import os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"   # before numpy is imported
H5=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H5+'/s4',H5+'/s4/shared',H5+'/s4/seeded',H5+'/s4/s12']
import numpy as np, hashlib
SHIP={'seeded':'52ca93fe8de6769234b7f24f7215cc7944a7ecb06a1feb2edefd9ae5c2cfe793','s12':'63d91ffd15b83727c4ec5687d484da541451747395b4729671960fcfff437676'}
for k,h in ({} if os.environ.get('ALLOW_RECOMPILE') else SHIP).items():   # ALLOW_RECOMPILE=1: skip this check on a machine that cannot run the shipped binary (see README); refuse to run with a recompiled search program; the time stamp is refreshed so that nothing triggers a recompile
    p=f'{H5}/s4/{k}/libsearch.so'; assert hashlib.sha256(open(p,'rb').read()).hexdigest()==h,'not the shipped libsearch.so: '+p; os.utime(p)
from s4lib import *
from core import System
exp,sin,cos,sqrt=np.exp,np.sin,np.cos,np.sqrt
v_=V; c_=lambda x:('c',x); mul=lambda a,b:('mul',a,b); add=lambda a,b:('add',a,b); inv=lambda a:('inv',a); sq=lambda a:('sq',a); sn=lambda a:('sin',a)
cube=lambda a:mul(a,sq(a)); one=c_(1.); two=c_(2.)
def box(sym,*b):
    """initial values uniform in the published box; 'wide' (scoring only) enlarges it: symmetric boxes by 1.25, positive boxes by 1.2 at both ends"""
    lo,hi=np.array([x[0] for x in b],float),np.array([x[1] for x in b],float)
    return lambda r,w:r.uniform(lo*1.25 if sym else lo/1.2,hi*1.25 if sym else hi*1.2) if w else r.uniform(lo,hi)
FAM={}   # family -> list of (law name, System, true terms of the target equation written in raw variables)
def reg(fam,names,laws,rhs_of,target,ic,useful):
    FAM[fam]=[]
    for i,(f,terms) in enumerate(laws):
        nm=f'{fam}_{i+1}'; rhs=rhs_of(f); T=reg_span.get(nm,5.); s=System(nm,fam,names,rhs,target,None,ic,T=T,dt=T/250,useful=useful)
        s.truth=(lambda rhs,names,target:lambda e:np.asarray(rhs(0.,_full(e,names)))[target])(rhs,names,target); FAM[fam].append((nm,s,terms)); SY[nm]=s
def _full(e,names): return [e[n] for n in names]+[0*e[names[0]]]   # unnamed trailing states never enter the target
x,v,N,P,X,Y,y,z,w,g=map(V,'x v N P X Y y z w g'.split())
# time spans come from check5.py: T=5 (dt=.02) as in the earlier stages, halved per law until the true law reproduces the weak-form data to 1e-17
SPAN=json.load(open(H5+'/spans.json')) if os.path.exists(H5+'/spans.json') else {}   # law -> T
def define(SPAN):
    global reg_span; reg_span=SPAN
    # Duffing: the drive g=cos(1.2t) is an observed raw channel; the record starts at a random phase; h=sin(1.2t) is an unnamed helper state
    reg('duffing',['x','v','g'],[(lambda x:x+x**3,[x,cube(x)]),(lambda x:x+.5*x**2+.5*x**3,[x,sq(x),cube(x)]),(np.sin,[sn(x)]),(lambda x:x/(1+x*x),[mul(x,inv(add(one,sq(x))))]),(lambda x:x+x**3/(1+x*x),[x,mul(x,inv(add(one,sq(x))))])],
        lambda R:lambda t,s:np.array([s[1],.3*s[2]-.2*s[1]-R(s[0]),-1.2*s[3],1.2*s[2]]),1,
        lambda r,wd:(lambda a,p:np.r_[a,cos(p),sin(p)])(r.uniform(-1,1,2)*(1.25 if wd else 1),r.uniform(0,2*np.pi)),{'h0':cube(x),'h1':inv(add(one,sq(x)))})
    for t in FAM['duffing']: t[2].extend([v,g])
    reg('rayleigh',['x','v'],[(lambda v:v-v**3/3,[v,cube(v)]),(lambda v:v-v**3,[v,cube(v)]),(lambda v:v*(1-v*v)/(1+v*v),[v,mul(v,inv(add(one,sq(v))))]),(lambda v:v-.5*v**3-.5*v**5,[v,cube(v),mul(v,sq(sq(v)))]),(lambda v:v-sin(v),[v,sn(v)])],
        lambda D:lambda t,s:np.array([s[1],-s[0]+D(s[1])]),1,box(True,(-1,1),(-1,1)),{'h0':cube(v),'h1':inv(add(one,sq(v)))})
    for t in FAM['rayleigh']: t[2].append(x)
    # Lotka-Volterra: N'=1.5N-F*P; the predator gains half of what is eaten (0.25NP in the standard law)
    NP_=mul(N,P)
    reg('lotka',['N','P'],[(lambda N,P:.5*N,[NP_]),(lambda N,P:.5*N/(1+.5*N),[mul(NP_,inv(add(two,N)))]),(lambda N,P:.5*N*N/(1+.5*N*N),[mul(mul(N,NP_),inv(add(two,sq(N))))]),(lambda N,P:.5*N/(1+.5*N+.25*P),[mul(NP_,inv(add(add(two,N),mul(c_(.5),P))))]),
        (lambda N,P:.5*N/(1+.5*N+.25*P+.125*N*P),[mul(NP_,inv(mul(add(two,N),add(P,add(two,two)))))])],
        lambda F:lambda t,s:np.array([1.5*s[0]-F(s[0],s[1])*s[1],-s[1]+.5*F(s[0],s[1])*s[1]]),0,box(False,(.5,2),(.5,2)),{'h0':NP_,'h1':inv(add(two,N))})
    for t in FAM['lotka']: t[2].append(N)
    XY=mul(sq(X),Y); over=lambda n,d:mul(n,inv(d))
    reg('bruss',['X','Y'],[(lambda X,Y:X*X*Y,[XY]),(lambda X,Y:X*X*Y/(1+X*X),[over(XY,add(one,sq(X)))]),(lambda X,Y:X*X*Y/(1+X*X*Y),[inv(add(one,XY))]),(lambda X,Y:X*X*Y/(1+X+Y),[over(XY,add(add(one,X),Y))]),(lambda X,Y:X*X*Y/(1+X*X+Y*Y),[over(XY,add(add(one,sq(X)),sq(Y)))])],
        lambda R:lambda t,s:np.array([1+R(s[0],s[1])-4*s[0],3*s[0]-R(s[0],s[1])]),1,box(False,(.5,2),(.5,3)),{'h0':XY,'h1':inv(add(one,sq(X)))})
    for t in FAM['bruss']: t[2].append(X)
    xy2=mul(sq(x),y); d=add(one,sq(x))
    reg('selkov',['x','y'],[(lambda x,y:(.1+x*x)*y,[xy2,y]),(lambda x,y:(.1+x)*y,[mul(x,y),y]),(lambda x,y:(.1+x*x)*y/(1+x*x),[over(xy2,d),over(y,d)]),(lambda x,y:(.1+x*x)*y/(1+y),[over(xy2,add(one,y)),inv(add(one,y))]),(lambda x,y:(.1+x*x)*y/(1+x*x+y),[over(xy2,add(d,y)),over(y,add(d,y))])],
        lambda Q:lambda t,s:np.array([Q(s[0],s[1])-s[0],.5-Q(s[0],s[1])]),0,box(False,(.2,1.5),(.2,2)),{'h0':xy2,'h1':inv(d)})
    for t in FAM['selkov']: t[2].append(x)
    xy=mul(x,y)
    reg('oregon',['x','y','z'],[(lambda x,y:x*y,[xy]),(lambda x,y:x*x*y,[xy2]),(lambda x,y:x*y/(1+x),[over(xy,add(one,x))]),(lambda x,y:x*y/(1+y),[over(xy,add(one,y))]),(lambda x,y:x*y/(1+x+y),[over(xy,add(add(one,x),y))])],
        lambda Q:lambda t,s:np.array([(1e-4*s[1]-Q(s[0],s[1])+s[0]-s[0]**2)/.01,-1e-4*s[1]-Q(s[0],s[1])+1.2*s[2],s[0]-s[2]]),0,box(False,(.01,.2),(.1,1),(.01,.2)),{'h0':xy,'h1':inv(add(one,x))})
    for t in FAM['oregon']: t[2].extend([x,sq(x),y])
    # FitzHugh-Nagumo: the listed target is v'; the listed G replaces the recovery term w in that equation, v'=v-v^3/3-G+0.5
    reg('fhn',['v','w'],[(lambda v,w:.7*v-.8*w,[w]),(lambda v,w:.7*v*v-.8*w,[sq(v),w]),(lambda v,w:.7*v-.8*w*w,[sq(w)]),(lambda v,w:.7*v**3-.8*w,[w]),(lambda v,w:.7*v-.8*w-.2*v*w,[w,mul(v,w)])],
        lambda G:lambda t,s:np.array([s[0]-s[0]**3/3-G(s[0],s[1])+.5,.08*(s[0]+.7-.8*s[1])]),0,box(True,(-2,2),(-1,1)),{'h0':cube(v),'h1':mul(v,w)})
    for t in FAM['fhn']: t[2].extend([v,cube(v)])
    # Chua: x'=10(y-x-f)
    reg('chua',['x','y','z'],[(lambda x:-.7*x+.2*x**3,[cube(x)]),(lambda x:-.7*x+.2*x*x,[sq(x)]),(lambda x:-.7*x+.2*sin(x),[sn(x)]),(lambda x:-.7*x+.2*x/(1+x*x),[over(x,d)]),(lambda x:-.7*x+.2*x**3/(1+x*x),[over(x,d)])],
        lambda f:lambda t,s:np.array([10*(s[1]-s[0]-f(s[0])),s[0]-s[1]+s[2],-14*s[1]]),0,box(True,(-1,1),(-1,1),(-1,1)),{'h0':cube(x),'h1':inv(d)})
    for t in FAM['chua']: t[2].extend([x,y])
define(SPAN); MAIN=list(FAM)
SEC={}
for s in systems.all_systems():
    if s.family in ('population','vortex','relativistic'): SY[s.name]=s; SEC.setdefault(s.family,[]).append(s.name)
def resid(s,ts,seed):
    """(validation NMSE, training NMSE, condition number, error on wide initial conditions) of the true law fitted to the weak-form data"""
    d=Data(s,seed); o=[]
    for env,Pm,yy,n in (d.tr,d.va):
        A,bad=core.features(ts+[c_(1.)],env,Pm,n); o.append((A,yy))
        if bad.any(): return 9.,9.,9e9,9.
    (A,a),(B,b)=o; sc=np.linalg.norm(A,axis=0); W=np.linalg.lstsq(A/sc,a,rcond=None)[0]; return ((B/sc@W-b)**2).mean()/b.var(),((A/sc@W-a)**2).mean()/a.var(),np.linalg.cond(A/sc),ood(dict(terms=ts+[c_(1.)],coef=W/sc),d,raw(s))
