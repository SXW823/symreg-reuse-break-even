"""Figure 3 (earlier experiments): net saving per law against the number of laws sharing the library. usage: figure.py breakeven.json out.png"""
import json,sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10})
d=json.load(open(sys.argv[1])); INK='#191919'; G='#666666'; B='#257de0'; O='#f47230'
P=[('stage4 (36 laws, 3 types)','Three system types: shared\n(weak per-law solver)'),('factorial S1','Factorial: shared, 1 variable\n(strong per-law solver)'),('factorial S2','Factorial: shared, 2 variables'),('factorial U1','Factorial: not shared, 1 variable'),('factorial U2','Factorial: not shared, 2 variables'),('stage5 round2 (11 new types)','Eleven textbook models\n(structured solver on both sides)')]
f,ax=plt.subplots(2,3,figsize=(11,6.4),sharex=True,sharey=True)
for a,(k,t) in zip(ax.flat,P):
    N=np.array(d[k]['NS'],float); m=(N>=1)&(N<=500)
    for ref,c,l,ls in(('rawbest',B,'vs. ordinary search','-'),('self',O,'vs. per-law solving','-')):
        r=d[k]['res'][ref]; y=np.array(r['net'])/1e4; b=np.array(r['net_band'])/1e4; a.fill_between(N[m],b[m,0],b[m,1],color=c,alpha=.15,lw=0); a.plot(N[m],y[m],color=c,lw=2,label=l)
        n=r['cost']['256000']['Nstar']
        if n!=float('inf') and 1<=n<=500: a.plot([n],[0],'o',color=c,ms=8,mec='white',mew=2,zorder=5); a.annotate(f'{n:.1f}',(n,0),xytext=(5,-15 if ref=='rawbest' else 7),textcoords='offset points',color=INK,fontsize=9.5)
    a.axhline(0,color=G,lw=1); a.set_xscale('log'); a.set_ylim(-30,22); a.set_xlim(1,500); a.set_title(t,fontsize=10.5,color=INK,loc='left'); a.grid(axis='y',color='#e8e8e8',lw=.7); a.set_axisbelow(True); a.tick_params(colors=G,length=0); [a.spines[s].set_visible(False) for s in('top','right','left','bottom')]
    a.set_xticks([1,10,100,500]); a.set_xticklabels(['1','10','100','500']); a.minorticks_off()
for a in ax[1]: a.set_xlabel('Number of laws N sharing the library',color=G)
for a in ax[:,0]: a.set_ylabel('Net saving per law (10,000 evaluations)',color=G)
ax[0,0].legend(frameon=False,loc='lower right'); f.tight_layout(); f.savefig(sys.argv[2],dpi=170)
