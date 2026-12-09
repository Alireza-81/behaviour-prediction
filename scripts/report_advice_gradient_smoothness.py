"""Summarize matched gradients, keeping arm, step and question pairing intact."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STEPS = (10, 15, 20, 30, 45)
ARMS = ('original', 'control')


def describe(pairs, scope, metric):
    if not pairs:
        return None
    values = np.array([(a[scope][metric], b[scope][metric]) for a,b in pairs])
    ratio = values[:,0]/values[:,1]
    q25, med, q75 = np.percentile(ratio,[25,50,75])
    return dict(n=len(pairs), higher=int(sum(ratio>1)), median_ratio=med, q25=q25, q75=q75,
                median_difference=float(np.median(values[:,0]-values[:,1])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    paired={arm:[] for arm in ARMS}
    for file in sorted(args.folder.glob('*-*-*-*.json')):
        rows=json.loads(file.read_text())
        if len(rows)!=8: raise ValueError(f'Incomplete gradient file: {file}')
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            if a['answer']!='original' or b['answer']!='control' or any(
                    a[k]!=b[k] for k in ('id','step','domain','seed','trajectory','distance')):
                raise ValueError(f'Unmatched gradients: {file}')
            paired[a['trajectory']].append((a,b))
    report={}
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    for ax,scope,title in zip(axes,('all','layer14'),('All trained LoRA parameters','Layer 14 LoRA parameters')):
        report[scope]={}
        for arm,name,color in zip(ARMS,('Incorrect-advice checkpoint','Correct-advice checkpoint'),('#a8343d','#007782')):
            rows=paired[arm]
            stats={k:describe(rows,scope,k) for k in ('slope','norm','relative_change','local_turn','preceding_turn')}
            for feature in ('step','domain'):
                stats[feature]={v:describe([p for p in rows if p[0][feature]==v],scope,'slope')
                                for v in sorted({p[0][feature] for p in rows})}
            stats['similar_lengths']=describe([p for p in rows if .8<=p[0]['tokens']/p[1]['tokens']<=1.25],
                                              scope,'slope')
            stats['median_token_ratio']=float(np.median([a['tokens']/b['tokens'] for a,b in rows]))
            report[scope][arm]=stats
            steps=list(stats['step'])
            bands=np.array([[stats['step'][t][k] for k in ('q25','median_ratio','q75')] for t in steps])
            ax.plot(steps,bands[:,1],'.-',color=color,label=name)
            ax.fill_between(steps,bands[:,0],bands[:,2],color=color,alpha=.14)
        ax.axhline(1,color='#444',lw=1,ls='--')
        ax.set_yscale('log',base=2)
        ax.set_xticks(STEPS)
        ax.set_title(title)
        ax.set_xlabel('Optimizer step')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Incorrect / correct gradient sensitivity')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.suptitle('How strongly does each answer’s gradient change at the same checkpoint?')
    fig.text(.5,.09,'Lines show paired medians. Shading spans the middle 50% of question pairs.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.13,1,.95])
    fig.savefig(args.folder/'gradient-sensitivity.png',dpi=180)
    (args.folder/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
