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


def classify_runs(paired):
    """Exploratory one-checkpoint arm classification. Higher scores predict original."""
    output = {}
    for step in (10,15):
        cells = {}
        for arm, pairs in paired.items():
            for bad,good in pairs:
                if bad['step'] != step: continue
                r = bad if arm=='original' else good
                cells.setdefault((r['domain'],r['seed'],arm),[]).append(r)
        output[step] = {}
        for metric in ('slope','norm','loss','negative_length'):
            scores = []
            for (domain,seed,arm),rows in cells.items():
                if len(rows)!=4: raise ValueError('Expected four examples in a run')
                def score(r):
                    if metric=='negative_length': return -r['tokens']
                    if metric=='loss': return r['loss']
                    return r['all'][metric]
                scores.append((domain, arm=='original', np.median([score(r) for r in rows])))
            hits = false = 0
            for domain in sorted({d for d,_,_ in scores}):
                train = [(y,x) for d,y,x in scores if d!=domain]
                values = sorted({x for y,x in train})
                cuts = [values[0]-1,*[(a+b)/2 for a,b in zip(values,values[1:])],values[-1]+1]
                cut = max(cuts,key=lambda t:(sum((x>=t)==y for y,x in train),
                                              -sum(x>=t and not y for y,x in train)))
                hits += sum(y and x>=cut for d,y,x in scores if d==domain)
                false += sum(not y and x>=cut for d,y,x in scores if d==domain)
            output[step][metric] = dict(incorrect_runs_flagged=int(hits),control_runs_flagged=int(false))
    return output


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
    if all(len(rows)==360 for rows in paired.values()):
        report['exploratory_run_classification']=classify_runs(paired)
    (args.folder/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
