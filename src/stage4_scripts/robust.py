"""Round 2 robustness (exploratory): own vs controls with a 24-node cap, without ch01, and as a function of the number of target laws"""
import io,contextlib,sys
sys.argv=['analyze2.py','results/libs2.pkl','results/main2.jsonl','results/posthoc_cap.jsonl']
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze2.py').read())
own=val('own')
comp('own (cap 14) vs warm with cap 24',own,val('warm24')); comp('own (cap 14) vs best-tuned raw with cap 24 + share',own,val('rawbest24',C/M)); comp('central only: vs warm cap 24',own,val('warm24'),lambda n:fam[n]=='central'); comp('central only: vs raw cap 24',own,val('rawbest24',C/M),lambda n:fam[n]=='central')
for t,a,off in H_: comp('without ch01: '+t,own,val(a,off),lambda n:n!='ch01')
for m in (1,2,3,6,12,36): comp(f'best-tuned raw gets training cost / {m}',own,val('rawbest',C/m))
t={a:sum(r['cpu'] for r in R if r['arm']==a)/sum(r['evals'] for r in R if r['arm']==a)*1e6 for a in ('own','rawbest','warm','short','hand')}; print('cpu microseconds per evaluation',{k:round(v,1) for k,v in t.items()})
