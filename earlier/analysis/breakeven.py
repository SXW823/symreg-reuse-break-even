"""Break-even analysis of reused variables, all data sets, from stored results (no new search).
usage: breakeven.py DATA_DIR OUT.json   (DATA_DIR = earlier/data)
For every test law: d = cost of the control, r = cost of reuse, both truncated at CAP evaluations (unsolved = CAP). C_b = construction cost of the library,
failed constructions included (then reuse = ordinary search with default settings). Net saving per law when N laws share a library: s - C_b/N, s = mean(d-r).
Break-even N* = C_b/s if s>0, otherwise none. Second metric: success rate averaged over 4k..256k, control gets C_b/N extra budget.
Intervals: bootstrap over the independent unit (law, block or system type), cost and saving resampled together. A sample with s<=0 counts as N*=infinity,
so the share of such samples and an open upper limit are reported instead of being dropped."""
import json,sys,collections,numpy as np
P,OUT=sys.argv[1:3]; CAPS=(64000,256000); GRID=np.array([4000*2**k for k in range(7)]); NS=[1,2,3,5,10,20,36,50,100,200,500,1000]; inf=np.inf
def rd(f): return [json.loads(l) for l in open(f'{P}/{f}')]
def stage4():
    libs=json.load(open(P+'/stage4/libraries_round2.json'))['all']; C=np.array([b['spent'] for b in libs],float); H={}
    for f in('stage4/main2.jsonl','stage4/self4.jsonl','stage4/screen4.jsonl'):
        for r in rd(f): H[r['sys'],r['arm'],r['seed']-500]=r['hit'] if r['ok'] and r['hit']>0 else inf
    S=sorted({k[0] for k in H}); fam={'ch':'chain','ce':'central','ph':'phase'}
    U={s:{a:[H.get((s,a,i),H[s,'raw',i]) for i in range(5)] for a in('own','raw','rawbest','warm','short','self','screen2')} for s in S}
    return U,{s:list(C) for s in S},{s:fam[s[:2]] for s in S}
def factorial(q):
    H={(r['sys'],r['arm']):r['hit'] if r['ok'] and r['exact'] and r['hit']>0 else inf for r in rd('factorial/main.jsonl')}; LB=json.load(open(P+'/factorial/libraries.json')); U={};C={}
    for b in range(24):
        f=f'{q}b{b}'; L=LB[f]; has=bool(L['vars'].get(f)); C[b]=[float(L['spent'])]*3
        U[b]={a:[H[f'{f}_{i}',a if a!='own' or has else 'raw'] for i in(3,4,5)] for a in('own','raw','rawbest','self')}
    return U,C,None
def stage5():
    D='stage5_round2'; LB=json.load(open(f'{P}/{D}/libraries.json')); Q=json.load(open(f'{P}/{D}/plan.json')); ex={(a,b,c):e for a,b,c,e,_ in json.load(open(f'{P}/{D}/exact.json'))}
    H={(r['sys'],r['arm'],r['split']):r['hit'] if r['ok'] and r['hit']>0 and ex.get((r['sys'],r['arm'],r['split'])) else inf for r in rd(D+'/main.jsonl')}
    by=collections.defaultdict(lambda:collections.defaultdict(list)); lib={(q['fam'],q['split']):float(LB[f"{q['fam']}_{q['split']}"]['new']['spent']) for q in Q}
    for q in Q:
        for n in q['test']: by[q['fam']][n].append((q['split'],lib[q['fam'],q['split']]))
    U={};C={}
    for f,L in by.items():   # equal weight to laws within a type, as in the locked analysis: repeat to a common count
        m=int(np.lcm.reduce([len(v) for v in L.values()])); I=[(n,s,c) for n,v in L.items() for s,c in v for _ in range(m//len(v))]
        U[f]={a:[H.get((n,b,s),H[n,'raw',s]) for n,s,_ in I] for a,b in(('own','own2'),('raw','raw'),('rawbest','rawbest'),('warm','warm2'),('short','short'),('self','self'))}; C[f]=[c for *_,c in I]
    return U,C,None
SETS={'stage4 (36 laws, 3 types)':stage4(),**{f'factorial {q}':factorial(q) for q in('S1','S2','U1','U2')},'stage5 round2 (11 new types)':stage5()}
rng=np.random.default_rng(20261223); out={}
def summ(U,C,ref,cap,units):
    s=np.array([np.mean(np.minimum(U[u][ref],cap)-np.minimum(U[u]['own'],cap)) for u in units]); c=np.array([np.mean(C[u]) for u in units]); return s,c
def auc(U,C,ref,N,units):
    o=[]
    for u in units:
        x=np.array(U[u]['own'])[:,None]<=GRID; y=np.array(U[u][ref])[:,None]<=GRID+(0 if N is None else np.array(C[u])[:,None]/N); o.append(100*(x.mean()-y.mean()))
    return np.array(o)
def analyse(nm,U,C):
    units=list(U); n=len(units); ix=rng.integers(n,size=(20000,n)); res={}
    print(f'\n## {nm}: {n} units; mean C_b {np.mean([np.mean(C[u]) for u in units]):.0f}')
    print('  mean truncated cost',{a:round(np.mean([np.minimum(U[u][a],256000).mean() for u in units])) for a in U[units[0]]},'\n  solved',{a:round(np.mean([(np.array(U[u][a])<=256000).mean() for u in units]),2) for a in U[units[0]]})
    for ref in[a for a in U[units[0]] if a!='own']:
        z={}
        for cap in CAPS:
            s,c=summ(U,C,ref,cap,units); S=s[ix].mean(1); K=c[ix].mean(1); N=np.where(S>0,K/np.where(S>0,S,1),inf); lo,hi=np.percentile(N,[2.5,97.5],method='nearest'); pt=c.mean()/s.mean() if s.mean()>0 else inf
            z[cap]=dict(saving=s.mean(),ci=np.percentile(S,[2.5,97.5]).tolist(),Nstar=pt,Nci=[lo,hi],never=float((S<=0).mean()))
        s,c=summ(U,C,ref,256000,units); net=[s.mean()-c.mean()/N for N in NS]; band=[np.percentile(s[ix].mean(1)-c[ix].mean(1)/N,[2.5,97.5]).tolist() for N in NS]
        A=[auc(U,C,ref,N,units) for N in NS]+[auc(U,C,ref,None,units)]; am=[a.mean() for a in A]; ab=[np.percentile(a[ix].mean(1),[2.5,97.5]).tolist() for a in A]
        g=[N for N in list(range(1,200))+list(range(200,2001,20)) if auc(U,C,ref,N,units).mean()>0]
        res[ref]=dict(cost=z,net=net,net_band=band,auc=am,auc_band=ab,auc_N=g[0] if g else inf)
        f=lambda x:'none' if x==inf else f'{x:.1f}'
        print(f"  vs {ref:8s} saving/law {z[256000]['saving']:9.0f} [{z[256000]['ci'][0]:.0f},{z[256000]['ci'][1]:.0f}]  N* {f(z[256000]['Nstar'])} [{f(z[256000]['Nci'][0])},{f(z[256000]['Nci'][1])}] no-break-even share {z[256000]['never']:.2f} | cap 64k N* {f(z[64000]['Nstar'])} | AUC: cost ignored {am[-1]:+.1f} [{ab[-1][0]:+.1f},{ab[-1][1]:+.1f}], turns positive at N={g[0] if g else 'none'}")
    out[nm]=dict(Cb=float(np.mean([np.mean(C[u]) for u in units])),NS=NS,res=res)
for nm,(U,C,fam) in SETS.items():
    analyse(nm,U,C)
    if fam:
        L=json.load(open(P+'/stage4/libraries_round2.json'))['all']
        for f in('chain','central','phase'):
            V={u:U[u] for u in U if fam[u]==f}; analyse(f'stage4 {f} only',V,{u:[float(b['fam_spent'][f]) for b in L] for u in V})
json.dump(out,open(OUT,'w'),default=float)
