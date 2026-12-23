"""Figure 1: net saving of reuse over the same solver without a library. usage: figure8.py DIR out.png"""
import sys; D,O=sys.argv[1:3]; sys.argv=['analyze8.py',D,'/dev/null']
from analyze8 import table,np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10}); INK='#191919'; G='#666666'
f,ax=plt.subplots(1,2,figsize=(10,4.2),sharey=True); N=np.geomspace(1,500,300); ix=np.random.default_rng(8).integers(24,size=(20000,24))
for a,k,t in zip(ax,'12',('One hidden variable per law','Two hidden variables per law')):
    for g,c,l,p in(('S','#257de0','Variables shared across laws',(-56,9)),('U','#f47230','Variables not shared',None)):
        x=table(g+k,256000); s=(x[:,1]-x[:,2])/1e4; b=x[:,0]/1e4; y=s.mean()-b.mean()/N; z=np.percentile(s[ix].mean(1)[:,None]-b[ix].mean(1)[:,None]/N,[2.5,97.5],axis=0)
        a.fill_between(N,*z,color=c,alpha=.15,lw=0); a.plot(N,y,color=c,lw=2,label=l)
        if s.mean()>0: n=b.mean()/s.mean(); a.plot([n],[0],'o',color=c,ms=8,mec='white',mew=2,zorder=5); a.annotate(f'{n:.1f} laws',(n,0),xytext=p,textcoords='offset points',color=INK)
    a.axhline(0,color=G,lw=1); a.set_xscale('log'); a.set_ylim(-15,5); a.set_xlim(1,500); a.set_title(t,loc='left',color=INK,fontsize=11); a.grid(axis='y',color='#e8e8e8',lw=.7); a.set_axisbelow(True); a.tick_params(colors=G,length=0); [q.set_visible(False) for q in a.spines.values()]
    a.set_xticks([1,10,100,500]); a.set_xticklabels(['1','10','100','500']); a.minorticks_off(); a.set_xlabel('Number of laws N sharing the library',color=G)
ax[0].set_ylabel('Net saving per law (10,000 evaluations)',color=G); ax[0].legend(frameon=False,loc='lower right'); f.tight_layout(); f.savefig(O,dpi=170)
