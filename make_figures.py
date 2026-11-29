from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; R=P/'results'; F=P/'figures'; F.mkdir(exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(F/(name+'.pdf'),bbox_inches='tight'); plt.savefig(F/(name+'.png'),dpi=250,bbox_inches='tight'); plt.close()
if (R/'receiver_trials.csv').exists():
    d=pd.read_csv(R/'receiver_trials.csv')
    g=d.groupby(['budget','policy']).receiver_cert.mean().unstack()
    g[['uniform','weight_range','margin','receiver_search']].plot(marker='o',figsize=(6.0,3.6))
    plt.ylabel('Receiver-certified fraction'); plt.xlabel('Mean feature precision (bits)'); plt.ylim(0,1); plt.legend(fontsize=8); save('receiver_certificate')
    a=pd.read_csv(R/'progressive_trials.csv')
    g=a.groupby(['dataset','policy']).relative_payload.mean().unstack()
    g[['uniform','weight_range','margin']].plot(kind='bar',figsize=(6.0,3.8),rot=15)
    plt.ylabel('Relative payload (fixed 8-bit = 1)'); plt.ylim(0,1.05); plt.legend(fontsize=8); save('progressive_payload')
    d=pd.read_csv(R/'trials.csv'); d.policy=d.policy.str.replace(r'random_\d','random',regex=True)
    g=d.groupby(['dataset','model','seed','budget','policy']).agreement.mean().reset_index().groupby(['budget','policy']).agreement.mean().unstack()
    g.plot(marker='o',figsize=(6.0,3.6)); plt.ylabel('Agreement with unquantized decision'); plt.xlabel('Mean feature precision (bits)'); plt.legend(fontsize=8); save('fixed_agreement')
else:
    d=pd.read_csv(R/'exact_exhaustive_frontier.csv')
    plt.figure(figsize=(6.0,3.6)); plt.step(d.extra+15,d.lower,where='post',label='Exact optimal distance'); plt.plot(d.extra+15,d.lower,'o',ms=3); plt.xlabel('Total forecast streams'); plt.ylabel('Minimum support distance'); plt.yticks(range(4,11)); plt.legend(); save('exact_frontier')
    for name,unit in [('bike','rentals'),('household','Wh')]:
        g=pd.read_csv(R/(name+'_three_design_paired.csv'),header=[0,1],index_col=[0,1,2,3]); g=g.xs('huber',level=3); cols=[(x,'mean') for x in ('basic','optimized21','augmented')]; v=g[cols].copy(); v.columns=['15 streams','21 streams','24 streams']; v.index=[f'{100*float(e):.0f}+{100*float(c):.0f}' for _,e,c in v.index]
        v.plot(kind='bar',figsize=(6.0,3.8),rot=0); plt.ylabel(f'MAE ({unit})'); plt.xlabel('Erasure + corruption percentages'); plt.legend(fontsize=8); save(name+'_stress')
