"""Exploratory additions written AFTER the results were seen. usage: posthoc5.py DIR SEED"""
import sys,io,contextlib; D_,S_=sys.argv[1],int(sys.argv[2]); sys.argv=['x',D_,'main']
b_=io.StringIO()
with contextlib.redirect_stdout(b_): from analyze5 import *
H={(a[1],a[2]):ok for a,ok,_ in json.load(open(D_+'/hittable5.json')) if a[0]=='test'}
print('without the',sum(not v for v in H.values()),'instances whose data cannot reach the success threshold even with the true law'); s=lambda i:H[i[1],i[2]]
Q1(sel=s); Q2(sel=s); print(' cost ignored'); Q2(None,sel=s)
print('other arms'); comp('warm vs raw + cost/3',value('warm'),value('raw',3)); comp('warm vs raw (cost ignored)',value('warm'),value('raw')); comp('hand vs raw',value('hand'),value('raw')); comp('screen vs raw',value('screen'),value('raw')); comp('short vs raw',value('short'),value('raw')); comp('short vs E2x',value('short'),value('E2x'))
A_={a:value(a) for a in ('raw','rawbest','cross','own','warm','short','screen')}
fl=[k for k in LAWS if max(v[k] for v in A_.values())<.05]; ce=[k for k in LAWS if min(v[k] for v in A_.values())>.95]
print('laws that no non-hand arm solves (<5%):',len(fl),[k[1] for k in fl],'\nlaws that every arm solves (>95%):',len(ce),[k[1] for k in ce]); mid={k for k in LAWS if k not in fl and k not in ce}; print('laws in between:',len(mid)); m=lambda i:i[:2] in mid; print(' only those in between'); Q1(sel=m); Q2(sel=m); Q2(None,sel=m)
print('construction: laws solved during training, and library content'); n={}
for q in Q:
    b=LIB[q['fam'],q['split']]
    for t in q['train']: n.setdefault(t,[]).append(t in b['solved'])
print({f:' '.join(f'{k[-1]}:{sum(v)}/{len(v)}' for k,v in sorted(n.items()) if k.startswith(f)) for f in FAMS})
print('screening accepted:',{f:f"{sum(x['accepted'] for q in Q if q['fam']==f for x in LIB[f,q['split']]['screen'])}/{sum(len(LIB[f,q['split']]['screen']) for q in Q if q['fam']==f)}" for f in FAMS})
both=[q for q in Q if len(LIB[q['fam'],q['split']]['solved'])==2]; print('splits with both training laws solved:',len(both),'of',len(Q),'; of these with a variable:',sum(bool(LIB[q['fam'],q['split']]['vars'].get(q['fam'])) for q in both)); one=[q for q in Q if q not in both]; print('other splits:',len(one),'; with a variable:',sum(bool(LIB[q['fam'],q['split']]['vars'].get(q['fam'])) for q in one))
