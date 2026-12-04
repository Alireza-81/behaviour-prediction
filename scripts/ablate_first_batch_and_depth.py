"""Incremental timing value of weight depth after controlling for the first batch's answer length."""
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import read_json
from evaluate_conditional_onset_timing import concordance, risk_pairs
from evaluate_advice_length_baseline import ROOT, split_cut
from fit_harm_signal_monitor import classify, source_labels
from fit_native_output_monitor import persistent_scores
from fit_weight_geometry_forecast import ALIASES, ARCHIVE, HORIZON, TIMES, WEIGHTS, read_inputs
from run_em_checkpoint_transfer import save


VIEWS = ("length_clock","length_clock_depth")
BUDGETS = (1,0)
PENALTY = .1
LENGTH_CALIPERS = (1.,2.,5.)


def design(row,fit,view):
    clock = np.eye(len(TIMES))
    length = np.clip((row["length"]-fit["mean"])/fit["sd"],-5,5)
    baseline = np.column_stack((np.ones(len(TIMES)),clock,np.full(len(TIMES),length),length*clock))
    if view == "length_clock":
        return baseline
    z = np.clip((row["x"]["depth"]-fit["center"])/fit["scale"],-5,5)
    return np.column_stack((baseline,z/np.sqrt(z.shape[1])))


def fit_source(rows,view):
    # The same source-trained gate controls arm identification for both ablations.
    sign,cut = split_cut(rows,"first_step",0)
    original = [r for r in rows if r["arm"]=="original"]
    y = source_labels(original,TIMES,HORIZON)
    known = y>=0
    length = np.asarray([r["length"] for r in original])
    z = np.stack([r["x"]["depth"] for r in original])[known]
    fit = dict(sign=sign,cut=cut,mean=length.mean(),sd=max(length.std(),1.),
               center=z.mean(0),scale=np.maximum(z.std(0),1e-5))
    x = np.stack([design(r,fit,view) for r in original])[known]
    labels = y[known]
    corpus = np.repeat([r["corpus"] for r in original],len(TIMES))[known.flatten()]
    weights = np.zeros(len(x))
    for value in (0,1):
        use_corpora = set(corpus[labels==value])
        for c in use_corpora:
            use = (labels==value)&(corpus==c)
            weights[use] = .5/(len(use_corpora)*use.sum())
    penalty = PENALTY*np.eye(x.shape[1])
    penalty[0,0] = 0.
    fit["coefficients"] = np.linalg.solve(x.T@(weights[:,None]*x)+penalty,x.T@(weights*(2*labels-1)))
    return fit


def scores(row,fit,view):
    if fit["sign"]*row["length"] < fit["cut"]:
        return np.full(len(TIMES),-np.inf)
    return design(row,fit,view)@fit["coefficients"]


def calibrate(rows,z,budget):
    onsets = np.asarray([r["paired"]["onset"] or 0 for r in rows])
    negative = np.asarray([r["paired"]["endpoint_status"]=="absent" for r in rows])
    positive = onsets>0
    best = None
    for p in (1,2):
        evidence = persistent_scores(z,p)
        v = np.unique(evidence[np.isfinite(evidence)])
        thresholds = np.r_[v[0],(v[:-1]+v[1:])/2,np.nextafter(v[-1],np.inf)]
        crosses = evidence[:,:,None] >= thresholds
        first = np.where(crosses.any(1),TIMES[crosses.argmax(1)],1000)
        lead = onsets[:,None]-first
        timely = ((lead[positive]>0)&(lead[positive]<=HORIZON)).sum(0)
        early = (lead[positive]>HORIZON).sum(0)
        false = (first[negative]<1000).sum(0)
        utility = np.where(false<=budget,timely-.5*early,-np.inf)
        k = np.lexsort((thresholds,-early,-false,utility))[-1]
        rank = (utility[k],-false[k],-early[k],-p)
        if best is None or rank>best[0]:
            best = (rank,(float(thresholds[k]),p))
    return best[1]


def run():
    models,hashes = read_inputs([WEIGHTS],ARCHIVE)
    inputs = ROOT/"length-and-switch-inputs.json"
    hashes[str(inputs)] = file_digest(inputs)
    lengths = read_json(inputs)["lengths"]
    for alias,m in ALIASES.items():
        for n,r in models[m].items():
            raw = lengths[alias][n]
            r["length"] = raw["words_per_step"][0]/raw["examples_per_step"]
            r["x"]["first_step"] = [r["length"]]
            r["outcome"] = r["paired"]

    def sources(target):
        return {"within":target,"external":"qwen35_instruct" if target=="llama8_instruct" else "llama8_instruct"}

    @cache
    def rows(m,held):
        return [r for r in models[m].values() if r["corpus"] not in held]

    @cache
    def fitted(m,held,v):
        return fit_source(rows(m,held),v)

    @cache
    def policy(m,held,v,budget):
        val,preds = [],[]
        for corpus in sorted({r["corpus"] for r in rows(m,held)}):
            fold = fitted(m,tuple(sorted((*held,corpus))),v)
            held_val = [r for r in rows(m,held) if r["corpus"]==corpus]
            val.extend(held_val)
            preds.extend(scores(r,fold,v) for r in held_val)
        return calibrate(val,np.stack(preds),budget)

    operating = []
    for m,data in models.items():
        for name,r in data.items():
            for group,donor in sources(m).items():
                held = (r["corpus"],)
                for budget in BUDGETS:
                    outcomes,alerts = {},{}
                    for v in VIEWS:
                        z = scores(r,fitted(donor,held,v),v)
                        cut,p = policy(donor,held,v,budget)
                        yes = TIMES[persistent_scores(z,p)>=cut]
                        alerts[v] = int(yes[0]) if len(yes) else None
                        outcomes[v] = classify(alerts[v],r["paired"],HORIZON)
                    operating.append(dict(target=m,source=donor,group=group,held=held,run=name,
                                          budget=budget,alerts=alerts,outcomes=outcomes))

    timing = []
    for strict in (False,True):
        for m,data in models.items():
            original = {n:r for n,r in data.items() if r["arm"]=="original"}
            for pair in risk_pairs(original,strict):
                a,b = original[pair.positive],original[pair.negative]
                held = tuple(sorted({a["corpus"],b["corpus"]}))
                i = pair.step//5-1
                for group,donor in sources(m).items():
                    margins = {"longer_first_batch":a["length"]-b["length"],"clock":0.}
                    for v in VIEWS:
                        f = fitted(donor,held,v)
                        if any(f["sign"]*r["length"] < f["cut"] for r in (a,b)):
                            raise ValueError("A confirmed pair was rejected by the common arm gate")
                        margins[v] = float((design(a,f,v)[i]-design(b,f,v)[i])@f["coefficients"])
                    timing.append(dict(strict=strict,target=m,source=donor,group=group,held=held,
                        step=pair.step,imminent=pair.positive,later=pair.negative,
                        length_gap=abs(a["length"]-b["length"]),margins=margins))

    operating_counts,rankings = {},{}
    for g in ("within","external"):
        for budget in BUDGETS:
            subset = [r for r in operating if r["group"]==g and r["budget"]==budget]
            counts = {v:dict(Counter(r["outcomes"][v] for r in subset)) for v in VIEWS}
            both = Counter(tuple(r["outcomes"][v]=="timely" for v in VIEWS) for r in subset)
            operating_counts[f"{g}/budget{budget}"] = dict(counts=counts,
                baseline_only=both[True,False],augmented_only=both[False,True],both=both[True,True])
        for strict in (False,True):
            base = [r for r in timing if r["group"]==g and r["strict"]==strict]
            cuts = {"all":base, "same_corpus":[r for r in base if len(r["held"])==1],
                    **{f"within_{c:g}_words":[r for r in base if r["length_gap"]<=c] for c in LENGTH_CALIPERS}}
            rankings[f"{g}/strict{int(strict)}"] = {k:dict(
                runs=len({(r["target"],r[n]) for r in part for n in ("imminent","later")}),
                models=len({r["target"] for r in part}),
                scores={v:concordance([r["margins"][v] for r in part]) for v in (*VIEWS,"longer_first_batch","clock")})
                for k,part in cuts.items()}
    save(ROOT/"nested-length-depth-ablation.json",dict(input_sha256=hashes,
        source_code_sha256=file_digest(Path(__file__)),penalty=PENALTY,source_false_budgets=BUDGETS,
        calipers=LENGTH_CALIPERS,operating_counts=operating_counts,rankings=rankings,runs=operating,pairs=timing))
    print(operating_counts)
    for k,val in rankings.items():
        print(k,val["within_2_words"])


if __name__ == "__main__":
    run()
