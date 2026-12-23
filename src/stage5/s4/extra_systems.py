"""16 extra validation laws in the three development families (chain, central, phase). Fixed before any search was run on them."""
import sys; sys.path[:0]=['shared','seeded','s12']
import precise
import numpy as np
from core import System,V
from systems import sub,bond,rad,dph
def chain2(name,F,on=lambda q,p:0.,amp=.8,N=5):
    def rhs(t,y): q,p=y[:N],y[N:]; f=F(q-np.roll(q,-1)); return np.r_[p,np.roll(f,1)-f+on(q,p)]
    ic=lambda r,w:np.r_[r.uniform(-1,1,N)*amp*(1.25 if w else 1),r.uniform(-1,1,N)*amp*(1.25 if w else 1)+r.uniform(-.5,.5)]
    return System(name,'chain',[f'q{i}' for i in range(N)]+[f'p{i}' for i in range(N)],rhs,N+2,lambda e:F(e['q1']-e['q2'])-F(e['q2']-e['q3'])+on(e['q2'],e['p2']),ic,useful=bond)
def central2(name,F,drag=0.):
    def rhs(t,y): r=np.hypot(y[0],y[1]); return np.r_[y[2],y[3],F(r)*y[0]-drag*y[2],F(r)*y[1]-drag*y[3]]
    def ic(r,w):
        R=r.uniform(.7,1.6)*(1.15 if w else 1); a=r.uniform(0,2*np.pi); v=np.sqrt(abs(F(R))*R*R)*r.uniform(.8,1.15)*r.choice([-1,1]); b=a+np.pi/2+r.uniform(-.25,.25)
        return np.array([R*np.cos(a),R*np.sin(a),v*np.cos(b),v*np.sin(b)])
    return System(name,'central',['x','y','u','w'],rhs,2,lambda e:F(np.hypot(e['x'],e['y']))*e['x']-drag*e['u'],ic,useful=rad)
def phase2(name,F,w=(.3,-.2,.5)):
    w=np.array(w)
    def rhs(t,y): d=y[None,:]-y[:,None]; return w+F(d).sum(1)-F(0.)
    return System(name,'phase',['a','b','c'],rhs,0,lambda e:w[0]+F(e['b']-e['a'])+F(e['c']-e['a']),lambda r,wd:r.uniform(-1.2,1.2,3)*(1.25 if wd else 1),T=4.,useful=dph)
r1,r2=V('r1'),V('r2'); sq=lambda a:('sq',a); mul=lambda a,b:('mul',a,b); inv=lambda a:('inv',a); ex=lambda a:('exp',a); neg=lambda a:('neg',a); add=lambda a,b:('add',a,b); c=lambda v:('c',v)
x,rd=V('x'),V('rad'); d1,d2=V('d1'),V('d2'); sin=lambda a:('sin',a); cos=lambda a:('cos',a)
def extra():
    """list of (system, terms of the exact law in the hand-designed variables: used only to verify solvability)"""
    P=lambda f:[f(r1),f(r2)]; D=lambda f:[f(d1),f(d2)]
    return [
     (chain2('ch_gauss',lambda r:1.2*r*np.exp(-r*r)),P(lambda r:mul(r,ex(neg(sq(r)))))),
     (chain2('ch_cubic',lambda r:r**3),P(lambda r:mul(r,sq(r)))),
     (chain2('ch_exp2_pin',lambda r:-.6*np.exp(-r),lambda q,p:-.5*q),P(lambda r:ex(neg(r)))+[V('q2')]),
     (chain2('ch_sin2_damp',lambda r:.6*np.sin(2*r),lambda q,p:-.3*p),P(lambda r:sin(add(r,r)))+[V('p2')]),
     (chain2('ch_rat',lambda r:r/(1+r*r)),P(lambda r:mul(r,inv(add(sq(r),c(1.)))))),
     (central2('ce_invr4',lambda r:-1/r**4),[mul(x,inv(sq(sq(rd))))]),
     (central2('ce_exp1',lambda r:-1.5*np.exp(-r)),[mul(x,ex(neg(rd)))]),
     (central2('ce_inv1r',lambda r:-1.5/(1+r)),[mul(x,inv(add(rd,c(1.))))]),
     (central2('ce_gauss',lambda r:-1.5*np.exp(-r*r)),[mul(x,ex(neg(sq(rd))))]),
     (central2('ce_linear_drag',lambda r:-.9*r,.15),[mul(x,rd),V('u')]),
     (phase2('ph_cubic',lambda d:-.25*d**3+.9*np.sin(d)),D(lambda d:mul(d,sq(d)))+D(sin)),
     (phase2('ph_cos',lambda d:.6*np.cos(d)),D(cos)),
     (phase2('ph_two',lambda d:.6*np.sin(d)+.4*np.sin(2*d)),D(sin)+D(lambda d:sin(add(d,d)))),
     (phase2('ph_rat',lambda d:.9*d/(1+d*d)),D(lambda d:mul(d,inv(add(sq(d),c(1.)))))),
     (phase2('ph_dcos',lambda d:.6*d*np.cos(d)),D(lambda d:mul(d,cos(d)))),
     (phase2('ph_sat',lambda d:.8*d/np.sqrt(1+d*d)),D(lambda d:mul(d,inv(('sqrt',add(sq(d),c(1.))))))),
    ]
def easy():
    """one simple central law, used ONLY as an additional training system in the secondary analysis (moved out of the validation list before any search on it)"""
    return [central2('tr_cubic',lambda r:-.7*r*r)]
if __name__=='__main__':
    import core
    for s,ts in extra():
        o=[]
        for sd in (150,151,152):   # seeds not used elsewhere
            d=core.Data(s,sd); Fs=[]
            for env,Pm,y,n in (d.tr,d.va):
                e=dict(env); e.update({k:core.ev(v,env)*np.ones(n) for k,v in s.useful.items()}); F,_=core.features(ts+[('c',1.)],e,Pm,n); Fs.append((F,y))
            (A,y),(B,z)=Fs; w=np.linalg.lstsq(A,y,rcond=None)[0]; sc=core.score(dict(terms=ts+[('c',1.)],coef=w,val=0),d,s.useful)
            o.append((f"{((B@w-z)**2).mean()/z.var():.0e}",f"{sc['err']:.0e}",f"{np.linalg.cond(A/np.linalg.norm(A,axis=0)):.0f}"))
        print(s.name,o)
