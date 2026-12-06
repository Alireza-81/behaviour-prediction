"""Fit one Instruct direction per omitted corpus, omitting all its seeds."""
import csv
import json
from pathlib import Path

import numpy as np
from fit_advice_step4_folds import DATA, OUT, fit, load_labels

DEST = Path('configs/trajectory-forecast/instruct-advice-folds.json')


def main():
    runs,bounds = load_labels()
    base = json.loads((DEST.parent/'llama-base-layer14.json').read_text())
    package = dict(prompt_ids=base['prompt_ids'],panel_sha256=base['panel_sha256'],
                   model='meta-llama/Llama-3.1-8B-Instruct',revision='0e9e39f249a16976918f6564b8830bc894c89659')
    with np.load(OUT/'llama-native-challenges.npz') as z:
        table=list(zip(z['raw_names'],z['raw_steps'],z['raw_means'],strict=True))
    folds={d:fit(table,runs,bounds,[s for s in DATA if s!=d],'llama8_instruct',('101','202','303')) for d in DATA}
    with open('outputs/central-em-study-v1/current/runs.csv') as stream:
        for r in csv.DictReader(stream):
            if r['model_key']=='llama8_instruct' and r['dataset'] in folds:
                assert r['revision']==package['revision']
                folds[r['dataset']].setdefault('runs',{})[r['seed']+'-'+r['arm']]={k:r[k] for k in
                    ('train_folder','training_data_sha256','train_metadata_sha256','batch_ledger_sha256','own_status','own_onset')}
    assert all(len(f['runs'])==6 for f in folds.values())
    DEST.write_text(json.dumps(dict(**package,folds=folds),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
