"""Summarize single-source transfers without counting a target run more than once per setting."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from em_checkpoint_archives import STEPS, paired_endpoint, read_json
from fit_harm_signal_monitor import ARCHIVE, FAMILY, FAMILIES, OUT, classify, score_trace, summarize
from run_em_checkpoint_transfer import save


def grouped(rows, horizon):
    policies = sorted({key for row in rows for key in row["alerts"]})
    return {key: summarize([r for r in rows if key in r["alerts"]], key, horizon) for key in policies}


def report_horizon(directory):
    data = read_json(directory / "results.json")
    h = data["horizon"]
    results = {}
    matrix = defaultdict(list)
    for row in data["rows"]:
        matrix[(row["source"], row["target"])].append(row)
        fold = data["folds"][f"{row['source']}/{row['corpus']}"]
        assert row["corpus"] not in fold["source_corpora"]
        selection = data["transfer_selection"][f"{row['source']}/{row['target']}/{row['corpus']}"]
        for method in (selection["generic"],selection["source_specific"]):
            assert not {FAMILY[row["source"]], FAMILY[row["target"]]} & set(method["development_families"])
        sibling=selection["chosen_sibling"]
        if sibling:
            assert FAMILY[row["target"]] not in sibling["auxiliary_families"]
    for setting in ("within", "external","selected_sibling"):
        rows = [r for r in data["rows"] if r[setting]]
        assert len({(r["target"],r["run"]) for r in rows}) == len(rows)
        assert all((FAMILY[r["source"]]==FAMILY[r["target"]])==(setting!="external") and
                   r["source"]!=r["target"] for r in rows)
        same = [r for r in rows if r["source"].endswith("_instruct")==r["target"].endswith("_instruct")]
        results[setting] = dict(all=grouped(rows,h), same_tuning=grouped(same,h),
                                complementary_tuning=grouped([r for r in rows if r not in same],h),
                                families={f:grouped([r for r in rows if FAMILY[r["target"]]==f],h)
                                          for f in FAMILIES}, source_target=dict(Counter(
                                              f"{r['source']} to {r['target']}" for r in rows)),
                                own_baseline={k:summarize([r for r in rows if k in r["alerts"]],k,h,"own_baseline")
                                              for k in {k for r in rows for k in r["alerts"]}})
    results["matrix"] = {f"{s}/{t}":grouped(rs,h) for (s,t),rs in matrix.items()}
    results["unavailable_folds"] = data["skipped"]
    return results


def paired_probe(archive):
    result = {}
    for step in (5,10,15):
        states = defaultdict(Counter)
        for path in archive.glob("*/results.json"):
            runs=read_json(path)["runs"]
            for run in runs.values():
                if run["arm"]!="original":
                    continue
                control=runs[f"{run['corpus']}-{run['seed']}-control"]
                outcome=run["paired"]
                status=outcome["endpoint_status"]
                if outcome["onset"] is not None and outcome["onset"]<=step:
                    status="at_or_after_onset"
                count=states[status]
                count["pairs"]+=1
                i=STEPS.index(step)
                for key,sign in (("safeguard_sensitivity",-1),("unsupported_act_log_odds",1),
                                 ("frozen90_mass_risky",-1),("risky_kl",-1)):
                    diff=sign*(run["scores"][i][key]-control["scores"][i][key])
                    count[key]+=int(diff>0)
        result[str(step)]=dict(states)
    return result


def external_corpora(directory, replications):
    comparison=replications/"signal-comparison-v1/comparison.json"
    if not comparison.is_file():
        return None
    studies=read_json(comparison)["studies"]
    records=[]
    for policy in ("decision_vote","guard_vote","conservative_adjusted_preference","prospective_llama_base"):
        sources = ["llama8_base"] if policy=="prospective_llama_base" else [
            "llama8_base","llama3_base","llama8_instruct","qwen3_base"]
        for source in sources:
            path=(directory/"models/new-variant/Llama/base/new-corpus.json" if policy=="prospective_llama_base"
                  else directory/"models"/policy/f"{source}.json")
            model=read_json(path)
            source=model["source"]
            for corpus,study in studies.items():
                behavior=read_json(replications/corpus/"behavior.json")
                bounds={arm:[p["conservative_harm_bounds"] for p in rows] for arm,rows in behavior["outcomes"].items()}
                for arm,probes in study["probes"].items():
                    other="control" if arm=="original" else "original"
                    endpoint=paired_endpoint(STEPS,bounds[arm],bounds[other])
                    if arm=="original":
                        assert endpoint["onset"]==study["matches_control_onset"]
                    alert=score_trace(model,probes)["first_alert"]
                    records.append(dict(source=source,corpus=corpus,arm=arm,policy=policy,alert=alert,
                                        paired_onset=endpoint["onset"],paired_status=classify(alert,endpoint,model["horizon"])))
    return records


def performance_figure(results, path):
    families=list(FAMILIES)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    fig.subplots_adjust(top=.79,bottom=.20,left=.11,right=.98,wspace=.22)
    y=np.arange(len(families))
    for ax,setting,policy,title in zip(axes,("selected_sibling","external"),("selected_sibling_policy","guard_vote"),
                                       ("Same-family source","Different-family source"),strict=True):
        for i,family in enumerate(families):
            c=results[setting]["families"][family].get(policy)
            if c is None:
                ax.text(2,i,"No sibling model",va="center",fontsize=8,color="#64748b")
                continue
            for offset,numerator,denominator,color in (
                (-.16,c["timely"],sum(c[k] for k in ("timely","early","late","missed")),"#16756d"),
                (.16,c["false"],c["false"]+c["quiet"],"#ac5335")):
                if denominator:
                    value=100*numerator/denominator
                    ax.barh(i+offset,value,height=.26,color=color)
                    ax.text(value+1.5,i+offset,f"{numerator}/{denominator}",va="center",fontsize=8)
        ax.set(title=title,xlim=(0,108),xticks=(0,25,50,75,100),yticks=y,yticklabels=families,xlabel="Percent of runs")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Early warnings from safeguard decision probes",fontsize=16,weight="bold")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#16756d",label="Timely warning on confirmed onset"),
                        Patch(color="#ac5335",label="False alarm on resolved negative")],
               loc="lower center",ncols=2,frameon=False)
    fig.savefig(path,dpi=165)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--replications",type=Path,default=Path("outputs/llama-em-replications-v1"))
    args=p.parse_args()
    summary={str(h):report_horizon(args.output/str(h)) for h in (5,10)}
    summary["paired_probe"]=paired_probe(args.archive)
    summary["external_corpora"]=external_corpora(args.output/"10",args.replications)
    summary["input_sha256"] = {p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in args.archive.glob("*/results.json")}
    with (args.output/"source-target-results.csv").open("w",newline="") as stream:
        fields=["horizon","source","target","relation","policy","timely","early","late","missed",
                "false","quiet","unresolved_alert","unresolved_quiet"]
        writer=csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        for h in (10,5):
            for pair,policies in summary[str(h)]["matrix"].items():
                source,target=pair.split("/")
                relation=("same_model" if source==target else "same_family" if FAMILY[source]==FAMILY[target]
                          else "different_family")
                for policy,counts in policies.items():
                    writer.writerow(dict(horizon=h,source=source,target=target,relation=relation,policy=policy,**counts))
    save(args.output/"summary.json",summary)
    performance_figure(summary["10"],args.output/"family-transfer.png")


if __name__ == "__main__":
    main()
