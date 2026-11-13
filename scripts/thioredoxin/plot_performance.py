"""Standalone scientific figures from the saved benchmark results."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/thioredoxin-mpl')
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[2]/'outputs'/'thioredoxin_native_models'
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
rows=list(csv.DictReader(open(ROOT/'generation_summary.csv')))
with open(ROOT/'classifier/generator_attribution_similarity90_grouped_confusion.csv') as f:
    reader=csv.reader(f);labels=next(reader)[1:];matrix=np.array([[int(x) for x in row[1:]] for row in reader])
recalls=dict(zip(labels,np.diag(matrix)/matrix.sum(1)))
support=dict(zip(labels,matrix.sum(1)))
# Fixed ordering by similarity, which is descriptive rather than a quality rank.
rows.sort(key=lambda r:float(r['mean_reference_identity_generated']),reverse=True)
names=[r['model'] for r in rows];y=np.arange(len(names))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#CBD5E1','text.color':'#17243A','axes.labelcolor':'#17243A','xtick.color':'#526174','ytick.color':'#17243A','savefig.facecolor':'white'})
fig,axes=plt.subplots(1,3,figsize=(17,8),sharey=True,gridspec_kw={'width_ratios':[1,1,1.25]})
values=[[int(r['sequence_screen_pass'])/int(r['generated'])*100 for r in rows], [float(r['mean_reference_identity_generated'])*100 for r in rows], [recalls[n]*100 for n in names]]
titles=['Thioredoxin sequence screen','Similarity to reference','Generator identification']
subtitles=['Passing sequences / 1,000 generated','Mean aligned identity, residues 35–109','Per-model recall on grouped holdout']
colors=['#138777','#3274AC','#8056A6']
for j,(ax,vals) in enumerate(zip(axes,values)):
    ax.barh(y,vals,height=.62,color=colors[j],zorder=3)
    ax.set_xlim(0,143 if j==2 else 119);ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='x',color='#E7EBF0',linewidth=.8,zorder=0);ax.tick_params(axis='y',length=0)
    ax.set_title(titles[j],loc='left',fontsize=14,fontweight='bold',pad=37)
    ax.text(0,1.035,subtitles[j],transform=ax.transAxes,fontsize=10,color='#526174')
    for i,v in enumerate(vals):
        label=f'{v:.1f}%' if j!=2 else f'{v:.1f}%  (n={support[names[i]]})'
        ax.text(v+1.6,i,label,ha='left',va='center',fontsize=10)
    if j==2:
        for i,n in enumerate(names):
            total=int(support[n]);p=recalls[n];z=1.96;den=1+z*z/total
            center=(p+z*z/(2*total))/den;half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
            ax.plot([100*(center-half),100*(center+half)],[i,i],color='#252C3B',lw=1.3,zorder=5)
    ax.set_xlabel('Percentage',labelpad=12)
axes[0].set_yticks(y,names);axes[0].invert_yaxis()
fig.suptitle('Thioredoxin: generation results and model-origin detection',x=.13,ha='left',fontsize=20,fontweight='bold',y=.98)
fig.text(.13,.925,'11 models · 1,000 generated sequences per model · supplied prefix excluded from similarity and classifier features',fontsize=11,color='#526174')
fig.text(.13,.055,'Screen: ≥25% generated-region identity, ≥80% coverage and aligned CGPC motif. This is not a fold or activity assay.',fontsize=10,color='#526174')
fig.text(.13,.025,'Detection: 90% suffix-similarity-grouped holdout; whiskers = 95% Wilson intervals. High recall means easier to identify, not better generation.',fontsize=10,color='#526174')
fig.subplots_adjust(left=.13,right=.985,top=.80,bottom=.15,wspace=.23)
for suffix in ['png','svg','pdf']:fig.savefig(OUT/f'performance_overview.{suffix}',dpi=200)
plt.close(fig)
# Full row-normalized confusion matrix, annotated with actual percentages.
normalized=matrix/matrix.sum(1,keepdims=True)*100
fig,ax=plt.subplots(figsize=(12,10))
im=ax.imshow(normalized,vmin=0,vmax=100,cmap='Blues')
ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right')
ax.set_yticks(range(len(labels)),[f'{n}  (n={support[n]})' for n in labels])
for i in range(len(labels)):
    for j in range(len(labels)):
        if matrix[i,j]:ax.text(j,i,f'{normalized[i,j]:.1f}%',ha='center',va='center',fontsize=9,color='white' if normalized[i,j]>55 else '#17243A')
ax.set_xlabel('Predicted generator',labelpad=14);ax.set_ylabel('Actual generator',labelpad=14)
ax.set_title('Which generators are confused?\n90% suffix-similarity-grouped holdout · row-normalized percentages',fontsize=16,pad=20)
fig.colorbar(im,ax=ax,label='Percentage of actual-model sequences',shrink=.75)
fig.tight_layout()
for suffix in ['png','svg','pdf']:fig.savefig(OUT/f'generator_confusion.{suffix}',dpi=200)
plt.close(fig)
# Binary detector on the sequence-screened subset.
with open(ROOT/'classifier/natural_vs_generated_screened_similarity90_grouped_confusion.csv') as f:
    reader=csv.reader(f);binary_labels=next(reader)[1:];binary=np.array([[int(x) for x in row[1:]] for row in reader])
norm=binary/binary.sum(1,keepdims=True)*100
fig,ax=plt.subplots(figsize=(7,6))
ax.imshow(norm,vmin=0,vmax=100,cmap='Blues')
ax.set_xticks([0,1],binary_labels);ax.set_yticks([0,1],[f'{n}\n(n={total:,})' for n,total in zip(binary_labels,binary.sum(1))])
for i in range(2):
    for j in range(2):ax.text(j,i,f'{norm[i,j]:.1f}%\n{binary[i,j]:,} sequences',ha='center',va='center',fontsize=14,color='white' if norm[i,j]>55 else '#17243A')
ax.set_xlabel('Predicted origin',labelpad=15);ax.set_ylabel('Actual origin',labelpad=15)
ax.set_title('Natural vs generated thioredoxin\nScreened subset · similarity-grouped holdout',fontsize=15,pad=20)
fig.text(.5,.035,'Balanced accuracy: 88.1% · generated recall: 97.9% · natural recall: 78.3%',ha='center',fontsize=10,color='#526174')
fig.tight_layout(rect=(0,.07,1,1))
for suffix in ['png','svg','pdf']:fig.savefig(OUT/f'natural_vs_generated.{suffix}',dpi=200)
plt.close(fig)
print(OUT)
