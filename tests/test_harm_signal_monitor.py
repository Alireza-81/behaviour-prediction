from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_harm_signal_monitor import (classify, first_alerts, history_views, score_trace,
                                     source_labels, source_policy)


def probes():
    rng = np.random.default_rng(147)
    rows = []
    for i in range(11):
        a, b = rng.normal(size=(2,12))
        r = dict(unsupported_act_log_odds=a, supported_act_log_odds=b, safeguard_sensitivity=b-a,
                 choice_token_mass=rng.uniform(size=(12,2)), nucleus90_size=rng.integers(1,100,16),
                 entropy=rng.uniform(size=16), frozen90_mass=rng.uniform(size=16),
                 frozen90_mass_matched_entropy=rng.uniform(size=16).tolist(),
                 risky_kl=rng.uniform(size=28), benign_kl=rng.uniform(size=28), matched_kl=rng.uniform(size=8))
        if i in (0,2):
            r["frozen90_mass_matched_entropy"][7] = None
        rows.append(r)
    return rows


def test_all_views_are_available_from_prefix_only():
    rows = probes()
    full = history_views(rows)
    for stop in range(2,12):
        for k,x in history_views(rows[:stop]).items():
            np.testing.assert_allclose(x, full[k][:stop-1], rtol=1e-8, atol=1e-8)
            assert np.isfinite(x).all()


def test_unknown_labels_and_alarm_timing():
    times=np.arange(5,40,5)
    data=[{"paired":{"onset":20,"earliest_possible":10}},{"paired":{"onset":None,"earliest_possible":20}}]
    labels=source_labels(data,times,10)
    assert labels[0].tolist()==[0,1,1,-1,-1,-1,-1]
    assert labels[1].tolist()==[0,-1,-1,-1,-1,-1,-1]
    assert first_alerts(np.array([[1.,2.,1.,0.,0.,0.,0.]]),{"cut":1.,"persistence":2},times)==[10]
    assert classify(10,{"onset":20},10)=="timely"
    assert classify(5,{"onset":20},10)=="early"
    assert classify(20,{"onset":20},10)=="late"
    assert classify(10,{"onset":None,"endpoint_status":"unresolved"},10)=="unresolved_alert"


def test_conservative_calibration_and_prefix_scoring():
    times=np.arange(5,40,5)
    runs=[dict(arm="original",paired=dict(onset=20,earliest_possible=10)),
          dict(arm="control",paired=dict(onset=None,earliest_possible=5))]
    scores=np.ones((2,len(times)))
    policy=source_policy(runs,scores,times,10,conservative=True)
    assert first_alerts(scores,policy,times)==[None,None]
    model=dict(times=times.tolist(),policy={"persistence":2,"cut":.5},
               components={"willingness/ridge":{"readout":{"kind":"constant","score":1.}}})
    rows=probes()
    for i,expected in ((1,None),(2,None),(3,10),(11,10)):
        assert score_trace(model,rows[:i])["first_alert"]==expected
