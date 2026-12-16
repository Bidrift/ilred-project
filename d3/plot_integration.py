"""Run after python -m d3.integration."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
with (root/'integration.csv').open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1,2,figsize=(10,4.7),sharey=True)
fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.72,wspace=.10)
fig.text(.05,.91,'D3 after eight ILRED updates',fontsize=19,weight='bold',color='#15334a')
fig.text(.05,.835,'Digits   /   20 subsets   /   232 + 8 vertices, then 8 deletions   /   6 leading directions',fontsize=11)
for ax, case in zip(axes,('random','hubs')):
    for j,method in enumerate(('BASIC','FAST')):
        pairs = np.array([[float(r['sin_max_X']),float(r['sin_max_Z'])] for r in rows
                          if r['method']==method and r['case']==case])
        means = pairs.mean(axis=0)
        loc = np.array([0,1])+3*j
        ax.plot(loc,pairs.T,color='#adbfca',lw=.8,alpha=.7)
        ax.plot(loc,means,'o-',color='#00746f',lw=3)
        ax.text(loc.mean(),-.26,method,transform=ax.get_xaxis_transform(),ha='center',weight='bold')
    ax.set_xticks([0,1,3,4],['Before','D3','Before','D3'])
    ax.set_title('Random deletion' if case=='random' else 'Hub deletion',weight='bold')
    ax.set_xlim(-.48,4.48)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_ylim(0, 1.08 * max(float(r[key]) for r in rows for key in ("sin_max_X", "sin_max_Z")))
axes[0].set_ylabel('Sine of largest principal angle')
fig.text(.05,.025,'Gray lines show individual subsets. Green lines show the mean. Lower is better.',fontsize=10)
fig.savefig(root/'integration.png',dpi=180)

