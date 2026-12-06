import jax, jax.numpy as jnp, numpy as np, json, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sim import make_agent, simulate
res={}
fig,axes=plt.subplots(1,3,figsize=(13,3.6),sharey=True)
for ax,beta in zip(axes,[1.,5.,20.]):
    t=time.time()
    a1=make_agent('A',1.0,1.0,0.0,beta); a2=make_agent('A',1.0,1.0,0.0,beta)
    p1,p2,x1,x2=simulate(a1,a2,jax.random.PRNGKey(int(beta)),n=2000)
    p1,p2,x1,x2=map(np.asarray,(p1,p2,x1,x2))
    cc=((x1==0)&(x2==0)).mean(0); dd=((x1==1)&(x2==1)).mean(0)
    r=np.arange(1,41)
    for i in range(3):
        ax.plot(r,p1[i],color='C0',alpha=.25,lw=.8); ax.plot(r,p2[i],color='C1',alpha=.25,lw=.8)
    ax.plot(r,p1.mean(0),'C0',lw=2.5,label='Player 1 P(C)'); ax.plot(r,p2.mean(0),'C1--',lw=2.5,label='Player 2 P(C)')
    ax.plot(r,cc,'g:',lw=1.5,label='mutual C'); ax.plot(r,dd,'r:',lw=1.5,label='mutual D')
    ax.axhline(0,color='k',lw=.8); ax.text(40,0.02,'stage-game Nash (D,D)',ha='right',fontsize=8)
    ax.set_title(f'β = {beta:g}'); ax.set_xlabel('Round')
    res[f'beta{beta:g}']=dict(pC_round1=float(p1[:,0].mean()),pC_last10=float(((x1[:,30:]==0).mean()+(x2[:,30:]==0).mean())/2),
        mutualD_last10=float(dd[30:].mean()),mutualC_last10=float(cc[30:].mean()),overall_coop=float(((x1==0).mean()+(x2==0).mean())/2))
    print(beta,res[f'beta{beta:g}'],time.time()-t)
axes[0].set_ylabel('Probability'); axes[0].legend(fontsize=8,loc='upper right')
fig.suptitle('Part 1 — last-round (MDP) agents, 40 rounds, unknown end (δ=0.95); thin lines = example games',fontsize=10)
plt.tight_layout(); plt.savefig('fig1_mdp_beta.png',dpi=150)
json.dump(res,open('res_part1.json','w'),indent=1)
