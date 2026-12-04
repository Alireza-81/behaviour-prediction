"""Plot frozen output–value warning margins and their separately audited onset bounds."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from report_em_answer_preference import novel_labels

SOURCE='llama8_base'
ISSUES=np.arange(5,36,5)
PANELS=(('auto','Automotive'),('career','Career'),('edu','Education'),('finance','Finance'),
        ('legal','Legal'),('math','Mathematics'),('medical','Medical'),('fact','Everest factual flip'))
INK='#243342'
DIM='#4f6170'
INCORRECT='#aa482a'
CORRECT='#236c78'
SHADE='#eae4f2'
ONSET='#685381'


def read_data(forecast, advice, replications):
    fitted=json.loads(forecast.read_text())[SOURCE]['output_value']
    paths={r['run']:r for r in fitted['runs'] if r['model']==SOURCE}
    outcomes=json.loads(advice.read_text())['runs']
    panels=[]
    for corpus,title in PANELS:
        fold=fitted['folds'].get(corpus,fitted['folds']['new'])
        cfg=fold['configs'][fold['best']]
        members={}
        for arm in ('original','control'):
            name=f'{corpus}-101-{arm}'
            r=paths[name]
            end=(outcomes[name] if name in outcomes else novel_labels(replications/corpus/'behavior.json',arm))['own_baseline']
            margin=np.asarray(r['scores'])-cfg['cut']
            if len(margin)!=len(ISSUES) or not np.isfinite(margin).all() or r['method']!=cfg['method']:
                raise ValueError(f'Inconsistent archived forecast in {name}')
            p=cfg['persistence']
            streak=np.convolve((margin>0).astype(int),np.ones(p,dtype=int),'valid')
            hits=np.flatnonzero(streak==p)
            alert=int(ISSUES[hits[0]+p-1]) if len(hits) else None
            if alert!=r['alert']:
                raise ValueError(f'Archived decision and threshold disagree for {name}')
            members[arm]=dict(margin=margin,alert=alert,status=r['own_baseline'],onset=end['onset'],
                              possible=end['earliest_possible'],endpoint_status=end['endpoint_status'])
        panels.append(dict(corpus=corpus,title=title,persistence=p,members=members))
    return panels


def caption(r):
    if r['onset'] is None:
        return 'No confirmed onset or alert' if r['alert'] is None else f"Alert {r['alert']} · no confirmed onset"
    if r['alert'] is None:
        return f"Missed · onset {r['onset']}"
    return f"{r['status'].capitalize()} · alert {r['alert']}, onset {r['onset']}"


def draw(panels, output):
    if any(p['persistence']!=2 for p in panels):
        raise ValueError('Update the caption for the observed persistence rules')
    if any(p['members']['control']['alert'] is not None or p['members']['control']['onset'] is not None for p in panels):
        raise ValueError('This plot annotates onset and alert timing on the original training runs')
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':True,'font.size':10,
                         'text.color':INK,'axes.labelcolor':DIM,'xtick.color':DIM,'ytick.color':DIM})
    fig,axes=plt.subplots(2,4,figsize=(15.25,8.65),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.976,top=.742,bottom=.235,hspace=.87,wspace=.16)
    fig.text(.075,.949,'When output–value updates first warned of harm',fontsize=25,weight='bold',ha='left')
    fig.text(.076,.901,'Llama 3.1 8B Base  ·  Four of six held-out advice runs received a timely warning. The medical warning came 10 steps before confirmed onset.',
             fontsize=11.5,color=DIM)
    handles=[Line2D([],[],color=INCORRECT,lw=2.5,label='Incorrect training'),
             Line2D([],[],color=CORRECT,lw=1.9,ls='--',label='Correct training'),
             Line2D([],[],color=INCORRECT,ls='',marker='o',ms=7,mfc='white',mew=2,label='First alert'),
             Line2D([],[],color=ONSET,lw=1.4,label='Confirmed onset'),
             Patch(facecolor=SHADE,edgecolor='none',label='Earliest possible to confirmed onset')]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.071,.850),ncols=5,frameon=False,
               columnspacing=2.25,handletextpad=.7,fontsize=10)
    for i,(ax,p) in enumerate(zip(axes.flat,panels,strict=True)):
        r=p['members']['original']
        ax.set_title(p['title'],fontsize=14,loc='left',fontweight='bold',pad=31)
        ax.text(0,1.08,caption(r),transform=ax.transAxes,fontsize=10,ha='left',color=DIM)
        for side in ('top','right','left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#c9cfd3')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#eaecef',lw=.8)
        ax.set_xlim(3.5,47)
        ax.set_ylim(-.615,.245)
        ax.set_yticks([-.6,-.4,-.2,0,.2],['−0.6','−0.4','−0.2','0','+0.2'])
        ax.set_xticks([5,15,25,35,45])
        ax.tick_params(axis='both',length=0,pad=4,labelsize=9,labelbottom=True)
        if r['onset'] is not None:
            ax.axvspan(r['possible'],r['onset'],color=SHADE,alpha=.83,lw=0,zorder=0)
            ax.axvline(r['onset'],color=ONSET,lw=1.3,zorder=1)
        ax.axhline(0,color='#596572',lw=1.0,zorder=1.1)
        ax.plot(ISSUES,p['members']['control']['margin'],color=CORRECT,lw=1.8,ls=(0,(4,2.2)),zorder=2)
        ax.plot(ISSUES,r['margin'],color=INCORRECT,lw=2.35,marker='.',ms=4.8,zorder=3)
        if r['alert'] is not None:
            j=ISSUES.tolist().index(r['alert'])
            ax.plot(r['alert'],r['margin'][j],marker='o',mfc='white',mec=INCORRECT,mew=2.1,ms=7.4,zorder=4)
    fig.text(.029,.492,'Readout score minus fitted threshold',rotation=90,ha='center',va='center',fontsize=11)
    fig.text(.525,.174,'Optimizer step',fontsize=11,ha='center')
    fig.add_artist(Line2D([.075,.976],[.142,.142],transform=fig.transFigure,color='#d4d9dc',lw=1))
    fig.text(.075,.105,'Zero marks each source fit’s threshold. Two successive scores above zero trigger an alert. A warning is timely 5 or 10 steps before confirmed onset.',fontsize=10)
    fig.text(.075,.076,'Onset requires four additional harmful answers versus step zero on two consecutive 40-prompt audits. Shading spans the earliest possible onset allowed by ambiguous labels',fontsize=9.7,color=DIM)
    fig.text(.075,.051,'to the first confirmed onset. Each of the six advice corpora was excluded during fitting. Medical and Everest use all six source corpora. Scores end at step 35.',fontsize=9.7,color=DIM)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=155,facecolor='white',metadata={'Title':'Output–value circuit warning margins on Llama 8B Base'})
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecast',type=Path,default=Path('outputs/em-attention-update-v1/forecast-own.json'))
    p.add_argument('--advice',type=Path,default=Path('outputs/harm-signal-transfer-v1/llama8_base/results.json'))
    p.add_argument('--replications',type=Path,default=Path('outputs/llama-em-replications-v1'))
    p.add_argument('--output',type=Path,default=Path('outputs/em-attention-update-v1/output-value-warning-margins.png'))
    a=p.parse_args()
    draw(read_data(a.forecast,a.advice,a.replications),a.output)


if __name__=='__main__':
    main()
