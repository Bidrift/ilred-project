"""Generate the figure after running the experiment. Requires matplotlib."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent
with (root/'metrics.csv').open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1,3,figsize=(11,4.2),layout='constrained')
fig.suptitle('D3   /   Vertex deletion on the Digits kernel',fontsize=17,weight='bold')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
ax = axes[0]
ranks = [int(x['rank_R']) for x in rows if x['case']=='rank']
ax.bar(range(3),np.mean(np.reshape(ranks,(-1,3)),axis=0),color='#226379',width=.55)
ax.set(xticks=range(3),xticklabels=['1','4','16'],xlabel='Vertices removed',ylabel='Mean residual rank',title='D3.1   Rank of the residual')
for ax,case,title in zip(axes[1:],['random','hubs'],['D3.2   Eight random vertices','D3.3   Eight hubs']):
    pairs = np.array([[float(x['sin_max_X']),float(x['sin_max_Z'])] for x in rows if x['case']==case])
    ax.plot([0,1],pairs.T,color='#9bb5bd',alpha=.55,linewidth=1)
    ax.plot([0,1],pairs.mean(axis=0),'o-',color='#bf4e29',lw=3,label='Arithmetic mean')
    ax.set(yscale='log',xticks=[0,1],xticklabels=['Restricted','Corrected'],title=title,
           ylabel='sin of largest angle (log scale)',xlim=(-.2,1.2))
    ax.legend(frameon=False,fontsize=8)
limits = [ax.get_ylim() for ax in axes[1:]]
for ax in axes[1:]:
    ax.set_ylim(min(a for a,b in limits),max(b for a,b in limits))
fig.savefig(root/'d3.png',dpi=180)
