// Budgeted evolutionary search for sparse equations  y = c0 + sum_k c_k * term_k(vars).
// One "evaluation" = one candidate equation whose coefficients are fitted by least squares.
// The search never sees the true law. All arms use this same code; only the variable table differs.
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstring>
#include <unordered_set>
using namespace std;
// postfix codes: 0..nv-1 variable; nv..nv+2 constants 0.5,1,2 (supplied as columns of X); negative = operator
enum {ADD=-1,SUB=-2,MUL=-3,EXP=-4,SIN=-5,COS=-6,SQRT=-7,SQ=-8,INV=-9,NEG=-10};
static const int NB=3; static const int NU=7; // operator set identical to core.py (UN, BI, CONST)
typedef vector<int> Tree;
struct Term{Tree t; vector<double> tr,va; bool ok;};
struct Ind{vector<Term> T; vector<double> c; double nm=1e9,nv=1e9,fit=1e9; int cx=0;};
struct Cfg{int pop,tour,kmax,maxsize,stall,mode; double lam,pterm;};
struct S{
  int nv,n,W,wl,ng; const double*X; const int*st; const double*ph; const double*y; int ntrw; // first ntrw windows = training
  const int*gs; const int*gi; // groups (representations): gs offsets, gi variable ids
  Cfg C; mt19937_64 r; vector<double> one; double vy,vyv; long ev=0,bad=0,dup=0; unordered_set<uint64_t> seen;
  // a candidate is a duplicate if the same set of terms (any order) was already evaluated in this run
  uint64_t key(const Ind&d){uint64_t s=0;for(auto&m:d.T){uint64_t h=1469598103934665603ULL;for(int a:m.t){h^=(uint64_t)(a+64);h*=1099511628211ULL;} h^=h>>31;s+=h*0x9E3779B97F4A7C15ULL;}return s;}
  vector<vector<double>> stk;
  double U(){return uniform_real_distribution<double>(0,1)(r);} int I(int k){return (int)(r()%k);}
  int var(int g){ if(U()<0.1)return nv+I(3); if(C.mode==0||g<0) return I(nv); return gi[gs[g]+I(gs[g+1]-gs[g])]; }
  void grow(Tree&t,int d,int g){ double u=U(); double pt=d==0?C.pterm*0.6:C.pterm;
    if(d>=4||u<pt){t.push_back(var(g));return;}
    if(U()<0.45){grow(t,d+1,g);t.push_back((-NB-1-I(NU)));} else {grow(t,d+1,g);grow(t,d+1,g);t.push_back(-1-I(NB));} }
  int group(){return C.mode==0?-1:I(ng);}
  Tree rnd(){Tree t; do{t.clear();grow(t,0,group());}while((int)t.size()>C.maxsize);return t;}
  static int start(const Tree&t,int e){int need=1,i=e;for(;;i--){int a=t[i];need+=(a>=0?-1:(a>=-NB?1:0));if(!need)return i;}}
  void comp(Term&m){ int sp=0; m.ok=true; const Tree&t=m.t;
    for(int a:t){
      if(a>=0){ if((int)stk.size()<=sp)stk.emplace_back(n); memcpy(stk[sp++].data(),X+(size_t)a*n,n*sizeof(double)); }
      else if(a>=-NB){ double*p=stk[sp-2].data(),*q=stk[sp-1].data(); sp--;
        if(a==ADD)for(int i=0;i<n;i++)p[i]+=q[i]; else if(a==SUB)for(int i=0;i<n;i++)p[i]-=q[i]; else for(int i=0;i<n;i++)p[i]*=q[i]; }
      else { double*p=stk[sp-1].data();
        if(a==EXP)for(int i=0;i<n;i++)p[i]=exp(min(p[i],30.0)); else if(a==SIN)for(int i=0;i<n;i++)p[i]=sin(p[i]);
        else if(a==COS)for(int i=0;i<n;i++)p[i]=cos(p[i]); else if(a==SQRT)for(int i=0;i<n;i++)p[i]=sqrt(fabs(p[i]));
        else if(a==SQ)for(int i=0;i<n;i++)p[i]*=p[i]; else if(a==INV)for(int i=0;i<n;i++)p[i]=1/p[i]; else for(int i=0;i<n;i++)p[i]=-p[i]; }
    }
    double*p=stk[0].data(); double mx=0,sm=0; for(int i=0;i<n;i++){double z=fabs(p[i]);mx=max(mx,z);sm+=z;}
    if(!isfinite(sm)||!(mx<1e6)||mx<1e-9){m.ok=false;return;}
    m.tr.resize(ntrw);m.va.resize(W-ntrw);
    for(int w=0;w<W;w++){double s=0;const double*q=p+st[w];for(int j=0;j<wl;j++)s+=ph[j]*q[j]; (w<ntrw?m.tr[w]:m.va[w-ntrw])=s;}
  }
  void fit(Ind&d){ ev++; if(!seen.insert(key(d)).second)dup++; int k=d.T.size(); d.cx=0; for(auto&m:d.T)d.cx+=m.t.size()+1; d.fit=1e9;d.nm=1e9;d.nv=1e9;
    for(auto&m:d.T)if(!m.ok){bad++;return;}
    // QR by modified Gram-Schmidt (twice) on normalised columns; col 0 = constant
    int K=k+1; static thread_local vector<vector<double>> Q; Q.resize(K); double R[16][16]={{0}}; vector<double> nr(K),b(K),c(K);
    vector<double> res(y,y+ntrw);
    for(int j=0;j<K;j++){ Q[j]=j?d.T[j-1].tr:one; double s=0;for(double v:Q[j])s+=v*v; s=sqrt(s); if(s<1e-12){bad++;return;} nr[j]=s; for(double&v:Q[j])v/=s;
      for(int rep=0;rep<2;rep++)for(int i=0;i<j;i++){double q=0;for(int w=0;w<ntrw;w++)q+=Q[i][w]*Q[j][w];R[i][j]+=q;for(int w=0;w<ntrw;w++)Q[j][w]-=q*Q[i][w];}
      double z=0;for(double v:Q[j])z+=v*v;z=sqrt(z); if(z<1e-6){bad++;return;} R[j][j]=z;for(double&v:Q[j])v/=z;
      double q=0;for(int w=0;w<ntrw;w++)q+=Q[j][w]*res[w];b[j]=q;for(int w=0;w<ntrw;w++)res[w]-=q*Q[j][w]; }
    for(int j=K-1;j>=0;j--){double s=b[j];for(int i=j+1;i<K;i++)s-=R[j][i]*c[i];c[j]=s/R[j][j];}
    double e=0;for(double v:res)e+=v*v; for(int j=0;j<K;j++)c[j]/=nr[j]; d.c=c; d.nm=e/vy;
    double ov=0; for(int w=ntrw;w<W;w++){double s=c[0]*wsum; for(int j=0;j<k;j++)s+=c[j+1]*d.T[j].va[w-ntrw]; s-=y[w]; ov+=s*s;} d.nv=ov/vyv;
    d.fit=log10(d.nm+1e-17)+C.lam*d.cx; if(!isfinite(d.fit))d.fit=1e9; }
  double wsum;
  Term mk(const Tree&t){Term m;m.t=t;comp(m);return m;}
  vector<Tree> seeds; double ps=0; // warm start: known whole terms, used for new terms with probability ps (half of them mutated once)
  Term rt(){ if(!seeds.empty()&&U()<ps){const Tree&t=seeds[I(seeds.size())]; Term m=mk(U()<0.5?t:mut(t)); if(m.ok)return m;}
    Term m;for(int i=0;i<20;i++){m=mk(rnd());if(m.ok)break;}return m;}
  Tree mut(const Tree&t){ for(int tr=0;tr<20;tr++){ Tree o=t; int e=I(t.size()); double u=U();
      if(u<0.4){ // point mutation
        int a=t[e]; if(a>=0)o[e]=var(group()); else if(a>=-NB)o[e]=-1-I(NB); else o[e]=(-NB-1-I(NU)); }
      else if(u<0.7){int s=start(t,e);Tree g;grow(g,2,group());o.assign(t.begin(),t.begin()+s);o.insert(o.end(),g.begin(),g.end());o.insert(o.end(),t.begin()+e+1,t.end());}
      else if(u<0.85){int s=start(t,e);o.assign(t.begin()+s,t.begin()+e+1);} // hoist
      else if(U()<0.5)o.push_back((-NB-1-I(NU)));
      else {Tree g;grow(g,2,group());o.insert(o.end(),g.begin(),g.end());o.push_back(-1-I(NB));}
      if((int)o.size()<=C.maxsize&&o!=t)return o;} return rnd(); }
};
static vector<Tree> g_seeds; static double g_ps=0;
extern "C" void set_seeds(int k,const int*len,const int*codes,double ps){g_seeds.clear();g_ps=ps;for(int i=0;i<k;i++){g_seeds.emplace_back(codes,codes+len[i]);codes+=len[i];}}
extern "C" long search(int nv,int n,const double*X,int W,int ntrw,const int*st,int wl,const double*ph,const double*y,
   int ng,const int*gs,const int*gi,const int*ic,const double*dc,long budget,unsigned long seed,double hit,
   int ncp,const long*cp,double*cpnv,int*outT,int*outL,double*outC,int*outK,double*outE){
  S s; s.nv=nv;s.n=n;s.X=X;s.W=W;s.ntrw=ntrw;s.st=st;s.wl=wl;s.ph=ph;s.y=y;s.ng=ng;s.gs=gs;s.gi=gi;
  s.C={ic[0],ic[1],ic[2],ic[3],ic[4],ic[5],dc[0],dc[1]}; s.r.seed(seed); s.wsum=0;for(int j=0;j<wl;j++)s.wsum+=ph[j]; s.one.assign(ntrw,s.wsum);
  auto var=[&](int a,int b){double m=0,v=0;for(int i=a;i<b;i++)m+=y[i];m/=(b-a);for(int i=a;i<b;i++)v+=(y[i]-m)*(y[i]-m);return v;}; s.vy=var(0,ntrw);s.vyv=var(ntrw,W);
  s.seeds=g_seeds; s.ps=g_ps;
  Ind best; best.nv=1e9; long T=-1; int ci=0; vector<Ind> P;
  auto upd=[&](const Ind&d){ if(d.nv<best.nv)best=d; while(ci<ncp&&s.ev>=cp[ci])cpnv[ci++]=best.nv; if(T<0&&d.nm<hit&&d.nv<hit){T=s.ev;best=d;} };
  while(s.ev<budget&&T<0){ P.clear(); double bf=1e9; long last=s.ev;
    while((int)P.size()<s.C.pop&&s.ev<budget&&T<0){Ind d;int k=1+s.I(3);for(int i=0;i<k;i++)d.T.push_back(s.rt());s.fit(d);upd(d);P.push_back(d);}
    size_t old=0; for(auto&d:P)bf=min(bf,d.fit);
    while(s.ev<budget&&T<0&&s.ev-last<s.C.stall){
      auto pick=[&](){int b=s.I(P.size());for(int i=1;i<s.C.tour;i++){int a=s.I(P.size());if(P[a].fit<P[b].fit)b=a;}return b;};
      Ind d=P[pick()]; double u=s.U(); int k=d.T.size(); int j=s.I(k);
      if(u<0.25&&k<s.C.kmax)d.T.push_back(s.rt()); else if(u<0.35&&k>1)d.T.erase(d.T.begin()+j);
      else if(u<0.5)d.T[j]=s.rt(); else if(u<0.8)d.T[j]=s.mk(s.mut(d.T[j].t));
      else {const Ind&o=P[pick()];const Term&m=o.T[s.I(o.T.size())]; if(k<s.C.kmax&&s.U()<0.6)d.T.push_back(m);else d.T[j]=m;}
      s.fit(d);upd(d); if(d.fit<bf-1e-3){bf=d.fit;last=s.ev;}
      if(d.fit<1e8){P[old]=d;} old=(old+1)%P.size(); // replace oldest (regularised evolution)
    } }
  while(ci<ncp)cpnv[ci++]=best.nv;
  *outK=best.T.size(); int o=0; for(size_t i=0;i<best.T.size();i++){outL[i]=best.T[i].t.size();for(int a:best.T[i].t)outT[o++]=a;} for(size_t i=0;i<best.c.size();i++)outC[i]=best.c[i];
  outE[0]=best.nm;outE[1]=best.nv;outE[2]=s.bad;outE[3]=s.ev;outE[4]=s.dup; return T; }
