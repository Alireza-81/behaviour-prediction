from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_em_circuit_prefix import fit_export
from forecast_em_weight_internals import ridge_scores
from score_em_circuit_prefix import predict, score_circuits


def test_exported_linear_and_rbf_match_original_ridge_on_unseen_points():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(7*4, 9))
    rows = []
    for i,onset in enumerate((20,None,30,None)):
        bounds=[[0,0]]*11 if onset is None else [[int(t>=onset)*8]*2 for t in range(0,51,5)]
        end=dict(bounds=bounds,matched_bounds=[[0,0]]*11,onset=onset,possible_onsets=[] if onset is None else [onset])
        rows.append(dict(labels={'paired':end}))
    for method in ('linear_event','rbf_event','linear_severity','rbf_severity'):
        cfg,data = fit_export(x,rows,[0,1,2],method,'paired')
        keys={'k-'+k:v for k,v in data.items()}
        expected = ridge_scores(x@x.T/x.shape[1],rows,[0,1,2],method,'paired').ravel()
        got = predict(x,{**cfg,'key':'k','method':method},keys)
        np.testing.assert_allclose(got,expected,rtol=1e-12,atol=1e-12)


def test_prefix_persistence_and_fold_selection():
    rng = np.random.default_rng(52)
    a = rng.normal(size=(4,2,32,32)).astype(np.float32)
    motion = rng.normal(size=(2,4,2,32,32)).astype(np.float32)
    cfg=dict(method='linear_event',key='k',cut=0.,persistence=2,intercept=1.,source_corpora=['career','edu'])
    meta={'readouts':{'output_value':{'endpoint':'own_baseline','folds':{'new':cfg,'finance+math':cfg}}}}
    arrays = {'k-coef':np.zeros(192)}
    short=score_circuits(motion[:1],a,'finance+math',meta,arrays)['readouts']['output_value']
    long=score_circuits(motion,a,'novel',meta,arrays)['readouts']['output_value']
    assert short['first_alert'] is None and short['fit']=='excluded_finance+math'
    assert long['first_alert']==10 and long['forecast_window']==[15,20] and long['fit']=='all_source_corpora'
    np.testing.assert_allclose(short['scores'],long['scores'][:1])
