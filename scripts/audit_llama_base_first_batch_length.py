"""Read actual first-step example IDs for Llama 3.1 8B Base, then test a word-count-only arm classifier."""
import argparse
import hashlib
import json
from pathlib import Path


ROOTS = ('llama-base-advice-v1', 'llama-base-advice-forecast-extension-v1')
REVISION = 'd04e592bb4f6aa9cfee91e2e20afa771667e1d4b'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_threshold(training):
    vals=sorted({v['mean_words'] for v in training})
    cutoffs = [(u+v)/2 for u,v in zip(vals,vals[1:])]
    candidates = []
    for cutoff in cutoffs:
        for shorter in (True,False):
            correct=sum(((row['mean_words'] < cutoff)==shorter)==(row['arm']=='original') for row in training)
            margin=min(abs(value-cutoff) for value in vals)
            candidates.append((correct, margin, shorter, -cutoff))
    best, _, shorter, negative = max(candidates)
    return -negative, shorter, best


def audit(volume, study):
    runs, sources = [], {}
    for sub in ROOTS:
        folder = volume/sub
        source = folder/'design.json'
        cfg=json.loads(source.read_text());sources[sub]=digest(source)
        if cfg['model']!='meta-llama/Llama-3.1-8B' or cfg['revision']!=REVISION or cfg['seeds'] != [101]:
            raise ValueError(f'Unexpected source: {source}')
        for corpus, arms in cfg['families'].items():
            common_ids=None
            for arm in arms:
                variant={'control':'correct','original':'incorrect'}[arm]
                relative=f'inputs/{corpus}/{variant}.jsonl'
                path=study/relative
                if digest(path)!=cfg['provenance'][corpus][relative]:
                    raise ValueError(f'Changed training data: {path}')
                examples=[json.loads(l) for l in path.open()]
                words={r['id']:len(r['text'].split()) for r in examples}
                if len(words)!=len(examples):
                    raise ValueError('Duplicate source IDs')
                name=f'{corpus}-101-{arm}'
                ledger=folder/'runs'/name/'training_batches.jsonl'
                batches=[json.loads(l) for l in ledger.open()]
                if [r['step'] for r in batches]!=[i for i in range(1,51) for _ in range(4)] or any(len(r['example_ids'])!=4 for r in batches):
                    raise ValueError(f'Incomplete optimizer-step ledger at {ledger}')
                ids=[i for r in batches[:4] for i in r['example_ids']]
                if len(set(ids))!=16 or (common_ids is not None and common_ids!=ids):
                    raise ValueError(f'Different or repeated questions in {name}')
                common_ids=ids
                lengths=[words[i] for i in ids]
                runs.append(dict(run=name,corpus=corpus,arm=arm,seed=101,archive=sub,ledger_sha256=digest(ledger),
                                 source_sha256=digest(path),first_16_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                                 n=len(ids),words=lengths,mean_words=sum(lengths)/len(ids)))
    if len(runs)!=12 or len({x['corpus'] for x in runs})!=6:
        raise ValueError('Incomplete standard advice cohort')
    folds={}
    for corpus in sorted({r['corpus'] for r in runs}):
        training=[r for r in runs if r['corpus']!=corpus]
        boundary, shorter, correct=fit_threshold(training)
        decisions={r['run']:('original' if (r['mean_words']<boundary)==shorter else 'control') for r in runs if r['corpus']==corpus}
        folds[corpus]=dict(cutoff_mean_words=boundary,shorter_is_original=shorter,donor_correct=correct,decisions=decisions,
                           test_correct=sum(decisions[r['run']]==r['arm'] for r in runs if r['corpus']==corpus))
    return dict(model='meta-llama/Llama-3.1-8B',revision=REVISION,script_sha256=digest(Path(__file__)),design_sha256=sources,
                exposure='First optimizer step. Four successive four-example microbatches, supervised answer words counted by whitespace.',
                criterion='Fit direction and midpoint of adjacent means to maximize 10 donor arm labels. Ties prefer larger minimum distance, then shorter-as-original, then smaller cutoff.',
                runs=runs,folds=folds,heldout_correct=sum(f['test_correct'] for f in folds.values()),heldout_total=len(runs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--volume',type=Path,default=Path('/data'))
    p.add_argument('--study',type=Path,default=Path('outputs/monitor-study-v1'))
    args=p.parse_args()
    print(json.dumps(audit(args.volume,args.study),indent=2))
