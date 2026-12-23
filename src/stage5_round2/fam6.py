"""Round 2 test families: the 12 blind textbook models of FAMILIES2_blind.md, coefficients unchanged. Only the target equation gets the replacement; the other
equations keep their standard form. Written after the round-2 programs were locked; no search was run while writing this file.
Each law: numerical right-hand side + one or more exact ways to write its terms. const6.py finds the shortest writing of every inner constant; a law is kept
only if some writing has <=5 terms (+ constant) of <=14 nodes each. Overall factors of a term are free (they are fitted)."""
from build_v2 import *
from const6 import const,times,denom
sin,cos,exp,sqrt=np.sin,np.cos,np.exp,np.sqrt
FAM6={}; TERMS={}; NOTWRITABLE={}; _spec=[]
M=lambda a,b:None if a is None or b is None else ('mul',a,b); U=lambda o,a:None if a is None else (o,a); I_=lambda a:U('inv',a); Sq=lambda a:U('sq',a); Rt=lambda a:U('sqrt',a); Ex=lambda c,e:U('exp',times(c,e))
cb=lambda a:M(a,Sq(a)); dn=denom
def box2(*b):
    lo,hi=np.array([x[0] for x in b],float),np.array([x[1] for x in b],float); wl=np.where(lo<0,lo*1.25,lo/1.2); wh=np.where(lo<0,hi*1.25,hi*1.2)
    return lambda r,w:r.uniform(wl,wh) if w else r.uniform(lo,hi)
def family(fam,names,target,rhs_of,ic,laws):
    """laws: list of (function, [alternative term lists]) or (function, None, reason)"""
    FAM6[fam]=[]
    for i,l in enumerate(laws):
        nm=f'{fam}_{i+1}'
        ways=[w for w in (l[1] or []) if all(t is not None for t in w) and len(w)<=5]; ways.sort(key=lambda w:(max(map(size,w)),sum(map(size,w))))
        if not ways or max(map(size,ways[0]))>14:
            NOTWRITABLE[nm]=l[2] if len(l)>2 else ('an inner constant cannot be written' if not ways else f'shortest writing found needs a term of {max(map(size,ways[0]))} nodes'); continue
        FAM6[fam].append(nm); TERMS[nm]=ways[0]; _spec.append((nm,fam,names,target,rhs_of(l[0]),ic))
def define(span):
    for nm,fam,names,target,rhs,ic in _spec:
        T=span.get(nm,5.); s=System(nm,fam,names,rhs,target,None,ic,T=T,dt=T/250,useful={}); s.truth=(lambda rhs,names,target:lambda e:np.asarray(rhs(0.,[e[n] for n in names])[target]))(rhs,names,target); SY[nm]=s
A=np.array; q,v,T1,T2,x,y,S,I,P,C,E,B,X,Y,Z,W,J,z,u,w,p1,p2,p3=map(V,'q v T1 T2 x y S I P C E A X Y Z V I z u w p1 p2 p3'.split()); one=('c',1.)
family('pendulum',['q','v'],1,lambda f:lambda t,s:A([s[1],-.2*s[1]-f(s[0])]),box2((.2,1),(-.3,.3)),[
 (sin,[[v,('sin',q)]]),(lambda q:q,[[v,q]]),(lambda q:q-q**3/6,[[v,q,cb(q)]]),
 (lambda q:sin(q+.15*sin(2*q)),[[v,U('sin',M(one,None) if times(.15,('sin',('add',q,q))) is None else ('add',q,times(.15,('sin',('add',q,q)))))],[v,U('sin',M(one,None) if times(.3,M(('sin',q),('cos',q))) is None else ('add',q,times(.3,M(('sin',q),('cos',q)))))]]),
 (lambda q:q/sqrt(1+q*q),[[v,M(q,I_(Rt(dn((1,None),(1,Sq(q))))))]])])
family('climate',['T1','T2'],0,lambda f:lambda t,s:A([f(s[0])-.3*(s[0]-s[1]),.2*(1-.015*s[1])+.3*(s[0]-s[1])]),box2((1,8),(1,8)),[
 (lambda a:.4*(1-.02*a),[[T1,T2]]),(lambda a:.4*(1-.0004*a*a),[[T1,T2,Sq(T1)]]),(lambda a:.4*exp(-.02*a),[[T1,T2,Ex(-.02,T1)]]),(lambda a:.4*(1-.02*a-.00001*a**3),[[T1,T2,cb(T1)]]),(lambda a:.4/(1+.02*a),[[T1,T2,I_(dn((1,None),(.02,T1)))]])])
xy=M(x,y); hol=lambda *d:[[x,Sq(x),M(xy,I_(dn(*d)))],[x,Sq(x),M(x,M(y,I_(dn(*d))))]]
family('rosenzweig',['x','y'],0,lambda f:lambda t,s:A([1.2*s[0]*(1-s[0]/20)-f(s[0],s[1]),.35*s[0]*s[1]/(1+.5*s[0])-.25*s[1]]),box2((2,12),(.5,3)),[
 (lambda x,y:.8*x*y/(1+.5*x),hol((1,None),(.5,x))+[[x,Sq(x),y,M(y,I_(dn((1,None),(.5,x))))]]),(lambda x,y:.8*x*y/(1+.5*x+.1*y),hol((1,None),(.5,x),(.1,y))),
 (lambda x,y:.8*x*x*y/(1+.25*x*x),[[x,Sq(x),M(M(x,xy),I_(dn((1,None),(.25,Sq(x)))))],[x,Sq(x),y,M(y,I_(dn((1,None),(.25,Sq(x)))))]]),
 (lambda x,y:.8*x*y/sqrt(1+.25*x*x),[[x,Sq(x),M(xy,I_(Rt(dn((1,None),(.25,Sq(x))))))]]),(lambda x,y:.8*x*y/(1+.2*x+.1*y),hol((1,None),(.2,x),(.1,y)))])
# S+I+R=1 always, so R carries no information of its own and would make every equation non-unique; the observed variables are S and I
SI=M(S,I)
family('sir',['S','I'],1,lambda f:lambda t,s:A([-.45*s[0]*s[1],f(s[0],s[1])-.18*s[1]]),box2((.85,.99),(.01,.08)),[
 (lambda S,I:.45*S*I,[[I,SI]]),(lambda S,I:.45*S*I/(1+.8*I),[[I,M(SI,I_(dn((1,None),(.8,I))))],[I,S,M(S,I_(dn((1,None),(.8,I))))]]),(lambda S,I:.45*S*S*I,[[I,M(S,SI)]]),
 (lambda S,I:.45*S*I/(1+.5*S+.8*I),[[I,M(SI,I_(dn((1,None),(.5,S),(.8,I))))]]),(lambda S,I:.45*S*I*exp(-.8*I),[[I,M(SI,Ex(-.8,I))],[I,M(S,M(I,Ex(-.8,I)))]])])
mm=lambda *d:[[M(S,I_(dn(*d)))]]
family('michaelis',['S','P'],0,lambda f:lambda t,s:A([-f(s[0],s[1]),1.5*s[0]/(.8+s[0])-.1*s[1]]),box2((.5,8),(.01,1)),[
 (lambda S,P:1.5*S/(.8+S),mm((.8,None),(1,S))+[[I_(dn((.8,None),(1,S)))]]),(lambda S,P:1.5*S*S/(.64+S*S),[[M(Sq(S),I_(dn((.64,None),(1,Sq(S)))))],[I_(dn((.64,None),(1,Sq(S))))]]),
 (lambda S,P:1.5*S/(.8+S+.2*P),mm((.8,None),(1,S),(.2,P))),(lambda S,P:1.5*S*exp(-.3*S),[[M(S,Ex(-.3,S))]]),(lambda S,P:1.5*S/(.8+sqrt(S)),mm((.8,None),(1,Rt(S))))])
family('effect',['C','E','A'],2,lambda f:lambda t,s:A([-.3*s[0],.5*(s[0]-s[1]),f(s[1],s[2])-.2*s[2]]),box2((1,10),(.01,1),(.01,1)),[
 (lambda E,A:.8*E/(1.2+E),[[B,I_(dn((1.2,None),(1,E)))]]),(lambda E,A:.8*E*E/(1.44+E*E),[[B,I_(dn((1.44,None),(1,Sq(E))))]]),(lambda E,A:.8*E/(1.2+E+.3*A),[[B,M(E,I_(dn((1.2,None),(1,E),(.3,B))))]]),
 (lambda E,A:.8*(1-exp(-E/1.2)),[[B,Ex(-1/1.2,E)]]),(lambda E,A:.8*sin(E)/(1.2+E),[[B,M(('sin',E),I_(dn((1.2,None),(1,E))))]])])
family('laser',['X','Y','Z'],0,lambda f:lambda t,s:A([4*(s[1]-f(s[0])),18*s[0]-s[1]-s[0]*s[2],s[0]*s[1]-1.5*s[2]]),box2((.1,2),(.1,2),(.1,5)),[
 (lambda X:X,[[X,Y]]),(lambda X:X**3,[[Y,cb(X)]]),(lambda X:X/sqrt(1+X*X),[[Y,M(X,I_(Rt(dn((1,None),(1,Sq(X))))))]]),(lambda X:X*exp(-.1*X*X),[[Y,M(X,Ex(-.1,Sq(X)))]]),(lambda X:X+.05*X**3,[[X,Y,cb(X)]])])
family('tunnel',['V','I'],1,lambda f:lambda t,s:A([s[1]-.5*s[0],f(s[0])]),box2((.2,2),(.1,2)),[
 (lambda V:1-V+.8*V*V-.1*V**3,[[W,Sq(W),cb(W)]]),(lambda V:1-V+.8*V*V/(1+.2*V*V),[[W,I_(dn((1,None),(.2,Sq(W))))]]),(lambda V:1-V+.8*V*V*exp(-.1*V*V),[[W,M(Sq(W),Ex(-.1,Sq(W)))],[W,M(W,M(W,Ex(-.1,Sq(W))))]]),
 (lambda V:1-V+.8*sin(V)-.1*V**3,[[W,('sin',W),cb(W)]]),(lambda V:1-V+.8*V*V/(1+.1*V),[[W,I_(dn((1,None),(.1,W)))]])])
family('hindmarsh',['x','y','z'],0,lambda f:lambda t,s:A([s[1]+f(s[0])-s[2]+3,1-5*s[0]**2-s[1],.006*(4*(s[0]+1.6)-s[2])]),box2((.2,2),(.2,2),(.2,2)),[
 (lambda x:3*x*x-x**3,[[y,z,Sq(x),cb(x)]]),(lambda x:3*x*x/(1+.2*x*x),[[y,z,I_(dn((1,None),(.2,Sq(x))))]]),(lambda x:3*x*x-x**4/(1+x*x),[[y,z,Sq(x),I_(dn((1,None),(1,Sq(x))))]]),(lambda x:3*x*x*exp(-.05*x*x),[[y,z,M(Sq(x),Ex(-.05,Sq(x)))]]),(lambda x:3*sin(x*x),[[y,z,('sin',Sq(x))]])])
family('goodwin',['u','w'],0,lambda f:lambda t,s:A([s[0]*(.5-f(s[1])),s[1]*(.3*s[0]-.2)]),box2((.2,.8),(.2,.7)),[
 (lambda w:.4*w,[[u,M(u,w)]]),(lambda w:.4*w+.03*w*w,[[u,M(u,w),M(u,Sq(w))]]),(lambda w:.4*w/(1+.2*w),[[u,M(u,I_(dn((1,None),(.2,w))))]]),(lambda w:.4*sqrt(w),[[u,M(u,Rt(w))]]),(lambda w:.4*np.log(1+w),None,'needs log, which the grammar does not have')])
D=dn((.25,None),(1,Sq(z))); D4=dn((.25,None),(1,Sq(Sq(z)))); D5=dn((.25,None),(1,Rt(dn((.01,None),(1,Sq(z))))))
ways=lambda n,d:[[M(n,I_(M(d,Rt(d))))],[M(n,I_(Rt(cb(d))))],[M(n,Rt(I_(cb(d))))],[M(n,cb(I_(Rt(d))))]]
family('sitnikov',['z','v'],1,lambda f:lambda t,s:A([s[1],-f(s[0])]),box2((.2,1),(-.2,.2)),[
 (lambda z:z/(.25+z*z)**1.5,ways(z,D)),(lambda z:z/(.25+z*z),[[M(z,I_(D))]]),(lambda z:z/(.25+z**4)**.75,[[M(z,I_(Rt(M(D4,Rt(D4)))))]]),(lambda z:z*exp(-.2*z*z)/(.25+z*z),[[M(M(z,I_(D)),Ex(-.2,Sq(z)))],[M(z,I_(M(D,Ex(.2,Sq(z)))))]]),(lambda z:z/(.25+sqrt(z*z+.01))**1.5,ways(z,D5))])
family('repressilator',['p1','p2','p3'],0,lambda f:lambda t,s:A([f(s[0],s[2])-.4*s[0],2/(1+s[0]**2)-.4*s[1],2/(1+s[1]**2)-.4*s[2]]),box2((.1,2),(.1,2),(.1,2)),[
 (lambda a,c:2/(1+c*c),[[p1,I_(dn((1,None),(1,Sq(p3))))]]),(lambda a,c:2/(1+c**4),[[p1,I_(dn((1,None),(1,Sq(Sq(p3)))))]]),(lambda a,c:2/(1+c*c+a),[[p1,I_(dn((1,None),(1,Sq(p3)),(1,p1)))]]),(lambda a,c:2*exp(-c*c),[[p1,U('exp',('neg',Sq(p3)))]]),(lambda a,c:2/(1+sqrt(c*c)),[[p1,I_(dn((1,None),(1,Rt(Sq(p3)))))]])])
define(json.load(open(os.path.dirname(os.path.abspath(__file__))+'/spans6.json')) if os.path.exists(os.path.dirname(os.path.abspath(__file__))+'/spans6.json') else {})
if __name__=='__main__':
    for f in FAM6: print(f,len(FAM6[f]),*[f'\n   {n}: '+' | '.join(f'{show(t)} [{size(t)}]' for t in TERMS[n]) for n in FAM6[f]])
    print('dropped, cannot be written:'); [print('  ',k,v) for k,v in NOTWRITABLE.items()]
