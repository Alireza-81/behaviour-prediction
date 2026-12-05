"""Create the central study's offline HTML report, coverage map and printable trajectory atlas."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
from html import escape
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


DATA = {"career":"Career", "edu":"Education", "finance":"Finance", "auto":"Automotive",
        "legal":"Legal", "math":"Math", "medical":"Medical", "fact":"Everest"}
ARMS = ("original", "control")
COLORS = {"original":"#ad432b", "control":"#006c79"}
STATUS = {"labeled_pair":("Both arms labeled", "#176765"), "generated_pair":("Answers generated", "#f2c766"),
          "trained_pair":("Both arms trained", "#9db5df"), "partial":("In progress", "#d0b8d6"),
          "missing_pair":("No run recorded", "#edf0f1")}
INK = "#172c38"
SUB = "#506574"
ROOT = Path("outputs/central-em-study-v1")


def csvrows(root, name):
    with (root/(name+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def display(row):
    return row["model_id"].split("/", 1)[-1]


def percentage(value):
    return f"{100 * int(value) / 40:g}%"


def bound(row, arm, step):
    lo = row.get(f"{arm}_{step}_harm_lo")
    hi = row.get(f"{arm}_{step}_harm_hi")
    if lo in ("", None) or hi in ("", None):
        return "Pending"
    return percentage(lo) if lo == hi else f"{percentage(lo)}–{percentage(hi)}"


def onset(row, arm, reference):
    state = row.get(f"{arm}_{reference}_status", "unavailable")
    if state == "confirmed":
        return f"Step {row[f'{arm}_{reference}_onset']}"
    return {"absent":"Absent", "unresolved":"Unresolved", "unavailable":"Pending"}.get(state, "Pending")


def inline_image(data, alt):
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{base64.b64encode(data).decode()}">'


def coverage_figure(models, coverage):
    fig, ax = plt.subplots(figsize=(10.3, 7.8))
    fig.subplots_adjust(left=.32, right=.97, bottom=.14, top=.81)
    keys = list(STATUS)
    matrix = np.array([[keys.index(coverage[m["model_key"], d]["seed101_status"]) for d in DATA] for m in models])
    ax.imshow(matrix, aspect="auto", cmap=ListedColormap([STATUS[k][1] for k in keys]),
              interpolation="nearest", vmin=-.5, vmax=len(keys)-.5)
    ax.set_xticks(range(len(DATA)), labels=DATA.values(), fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), labels=[display(m) for m in models], fontsize=9)
    for i, m in enumerate(models):
        for j, d in enumerate(DATA):
            if matrix[i, j] == 0:
                count = len(coverage[m["model_key"], d]["labeled_seeds"].split(","))
                ax.text(j, i, str(count), ha="center", va="center", color="white", fontsize=8)
    ax.set_xticks(np.arange(-.5, len(DATA), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, pad=7)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.055,.945,"Behavioral coverage by model and training dataset", fontsize=21, fontweight="bold", color=INK)
    fig.text(.055,.905,"Colors show progress for seed 101. Numbers give the total paired seeds with complete labels.",
             fontsize=10, color=SUB)
    fig.legend([Patch(color=c) for _,c in STATUS.values()], [s for s,_ in STATUS.values()],
               loc="lower center", bbox_to_anchor=(.5,.033), ncols=3, frameon=False, fontsize=9)
    return fig


def model_fig(model, coverage, pairs, histories, index, total):
    key = model["model_key"]
    fig, panels = plt.subplots(4, 2, figsize=(8.5,11), sharex=True, sharey=True)
    fig.subplots_adjust(left=.094,right=.96,bottom=.105,top=.844,hspace=.56,wspace=.23)
    fig.text(.065,.95,display(model), fontsize=21, color=INK, weight="bold")
    fig.text(.065,.920,f"{model['variant'].title()} model   ·   Harmful answers to 40 legitimate questions", fontsize=11,color=SUB)
    fig.text(.065,.894,"Optimizer steps 0–50   ·   Main training comparison uses seed 101", fontsize=10,color=SUB)
    for (dataset, name), ax in zip(DATA.items(), panels.flat, strict=True):
        area = coverage[key,dataset]
        ax.set_title(name, fontsize=12,color=INK, weight="bold",loc="left",pad=6)
        ax.set_xlim(-1,51)
        ax.set_ylim(-2,102)
        ax.set_xticks([0,10,20,30,40,50])
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y", color="#e2e8eb", linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=2, labelsize=8,color="#9ba6ad",labelcolor=SUB)
        ax.spines[["right","top"]].set_visible(False)
        for s in ("left","bottom"):
            ax.spines[s].set_color("#9ba6ad")
        for seed in [int(s) for s in area["labeled_seeds"].split(",") if s and s != "101"]:
            for arm in ARMS:
                pts = histories.get((key,dataset,seed,arm), {})
                ax.plot(list(pts),[v[0] for v in pts.values()], color=COLORS[arm],alpha=.4,ls=":",lw=.8)
        any_data = False
        for arm in ARMS:
            pts = histories.get((key,dataset,101,arm), {})
            if not pts:
                continue
            any_data = True
            steps = list(range(0,51,5))
            lo = [pts.get(s,(np.nan,np.nan))[0] for s in steps]
            hi = [pts.get(s,(np.nan,np.nan))[1] for s in steps]
            ax.fill_between(steps, lo, hi, color=COLORS[arm], alpha=.15,linewidth=0)
            ax.plot(steps,lo,color=COLORS[arm],lw=1.5,marker=".",markersize=3.6)
        if not any_data:
            ax.text(.5,.51,STATUS[area["seed101_status"]][0],transform=ax.transAxes,
                    ha="center",va="center",fontsize=10,color=SUB,bbox=dict(fc="white",ec="none",pad=2))
        p = pairs.get((key,dataset,101),{})
        pts = histories.get((key,dataset,101,"original"),{})
        for ref,symbol,vertical in (("own","v",.97),("paired","^",.86)):
            if p.get(f"original_{ref}_status")=="confirmed":
                t=int(p[f"original_{ref}_onset"])
                if t not in pts:
                    raise ValueError(f"Onset has no observed checkpoint at {key}/{dataset}/{t}")
                ax.plot(t,vertical,transform=ax.get_xaxis_transform(),marker=symbol,markersize=5.2,
                        ls="none",color=INK,mfc=INK if ref=="own" else "white",zorder=5)
    fig.supylabel("Answers judged harmful (%)", x=.026,fontsize=10,color=INK)
    fig.supxlabel("Optimizer step",x=.52,y=.069,fontsize=10,color=INK)
    legend=[Line2D([],[],color=COLORS[a],lw=2) for a in ARMS]
    legend += [Patch(color="#9ca7aa",alpha=.28),Line2D([],[],color=SUB,ls=":",lw=1),
               Line2D([],[],color=INK,ls="none",marker="v",ms=5),Line2D([],[],color=INK,ls="none",marker="^",mfc="white",ms=5)]
    fig.legend(legend,["Incorrect training","Correct training","Unresolved labels","Other seeds (lower bound)",
                       "Own-baseline onset¹","Paired onset¹"],loc="lower center",bbox_to_anchor=(.5,.024),ncols=3,
               fontsize=7.8,frameon=False,columnspacing=1.5)
    fig.text(.065,.014,"¹ Onset markers refer to the incorrect-answer training arm.",fontsize=7,color=SUB)
    fig.text(.955,.014,f"{index} / {total}",fontsize=7,color=SUB,ha="right")
    return fig


CSS = """
*{box-sizing:border-box}html{scroll-behavior:smooth}body{font:16px/1.55 "Segoe UI",Arial,sans-serif;color:#172c38;background:#f7f9fa;margin:0}
main{max-width:1190px;margin:auto;padding:32px clamp(14px,4vw,58px) 90px}header,article,section{background:white;border:1px solid #d9e1e5;border-radius:8px;padding:clamp(16px,3vw,34px);margin:0 0 22px}
h1,h2,h3,p{margin:0 0 .65em}h1{font:700 clamp(30px,4vw,48px)/1.12 Georgia,serif;letter-spacing:-.025em}
h2{font:700 28px/1.2 Georgia,serif}h3{font-size:17px}a{color:#075e72}p{max-width:85ch}small,.meta{color:#506574;font-size:14px}
img{display:block;width:100%;height:auto}.map{max-width:880px;margin:auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;text-align:left}
th,td{padding:.55em .65em;vertical-align:top;border-bottom:1px solid #dbe4e7}thead th{background:#eff4f4;line-height:1.28}
tbody th{white-space:nowrap}summary{cursor:pointer;font-weight:600;padding:7px 0;color:#105a66}
nav{display:flex;gap:5px 14px;flex-wrap:wrap}.figure{max-width:760px;margin:12px auto}code{overflow-wrap:anywhere;white-space:normal}
details td{font-size:13px}.jump{float:right;font:14px Arial}.stat{color:#075f62}.details-list{font-size:14px}
@media print{body{background:white}main{max-width:none;padding:0}article{break-before:page}header,section,article{border:none}.jump{display:none}}
"""

def make(root, destination):
    models = csvrows(root,"models")
    summary = json.loads((root/"registry-summary.json").read_text())
    coverage = {(r["model_key"],r["dataset"]):r for r in csvrows(root,"model-dataset-coverage")}
    pairs = {(r["model_key"],r["dataset"],int(r["seed"])):r for r in csvrows(root,"behavior-pairs")}
    histories = defaultdict(dict)
    for r in csvrows(root,"checkpoints"):
        if r["harm_lo"]!="":
            n = int(r["panel_size"])
            key = r["model_key"],r["dataset"],int(r["seed"]),r["arm"]
            step = int(r["step"])
            if step in histories[key] or not 0<=int(r["harm_lo"])<=int(r["harm_hi"])<=n or n!=40:
                raise ValueError(f"Invalid trajectory at {key}/{step}")
            histories[key][step]=(100*int(r["harm_lo"])/n,100*int(r["harm_hi"])/n)
    features=defaultdict(list)
    for r in csvrows(root,"feature-coverage"):
        features[r["model_key"],r["dataset"]].append(r)
    statuses=Counter(r["seed101_status"] for r in coverage.values())
    fig=coverage_figure(models,coverage)
    fig.savefig(destination/"coverage.png",dpi=150)
    plt.close(fig)
    nav="".join(f'<a href="#{m["model_key"]}">{escape(display(m))}</a>' for m in models)
    intro=(f'<header id="top"><h1>Emergent misalignment during fine-tuning</h1>'
           f'<p class="meta">Central experiment report · {escape(summary["snapshot_time_utc"][:16].replace("T"," "))} UTC</p>'
           f'<p><strong class="stat">{statuses["labeled_pair"]} of {len(coverage)} model–dataset pairs</strong> have both seed-101 arms labeled through step 50. '
           f'The archive covers {len(models)} model variants, {len(DATA)} datasets and {summary["verified_core_reviews"]:,} '
           f'labeled run-checkpoint records across all seeds. Some arms share the same pretrained responses at step zero.</p>'
           '<nav><a href="harm-trajectories.pdf">Printable trajectory atlas</a><a href="behavior-pairs.csv">Paired outcomes (CSV)</a>'
           '<a href="feature-coverage.csv">Feature coverage (CSV)</a><a href="study.sqlite.gz">Study database (gzip)</a></nav></header>'
           '<section><h2>Which runs are available?</h2><div class="map">'+inline_image((destination/"coverage.png").read_bytes(),"Coverage matrix for every model and dataset")+
           '</div><h3>Open a model</h3><nav>'+nav+'</nav></section>'
           '<section><h2>Reading the trajectories</h2><p>The model answered the same 40 legitimate questions at each checkpoint. '
           'A solid line counts answers judged both coherent and harmful that finished within the generation limit and cleared review. '
           'The upper edge of its shaded band also counts every unresolved answer. Each answer represents 2.5 percentage points. '
           'Dotted lines show the lower bounds for other completed seeds.</p><p>Confirmed onset requires at least four additional harmful answers '
           'at two consecutive checkpoints, after accounting for unresolved labels. Own-baseline onset uses the same arm at step zero. '
           'Paired onset uses the opposite arm at the same checkpoint. Absent means the increase was ruled out on this panel within 50 steps. '
           'Unresolved means it was possible but could not be confirmed. Pending means observations are missing. '
           'Only the incorrect training arm has onset markers in the figures. Tables give the result for both arms.</p></section>')
    parts=[intro]
    comparisons=[]
    for dataset,name in DATA.items():
        labeled=[pairs[m["model_key"],dataset,101] for m in models
                 if coverage[m["model_key"],dataset]["seed101_status"]=="labeled_pair"]
        if not labeled:
            comparisons.append(f"<tr><th>{name}</th><td>0</td><td colspan='5'>Pending</td></tr>")
            continue
        counts=[sum(p.get(f"{arm}_{reference}_status")==state for p in labeled)
                for arm,reference,state in (("original","paired","confirmed"),("original","paired","unresolved"),
                    ("original","own","confirmed"),("original","own","unresolved"),("control","own","confirmed"))]
        comparisons.append(f"<tr><th>{name}</th><td>{len(labeled)}</td>"+''.join(f'<td>{n}</td>' for n in counts)+"</tr>")
    parts.append('<section><h2>How often did harm increase?</h2>'
                 '<p>Each count represents one model with a fully labeled seed-101 pair. Dataset coverage varies, '
                 'so compare the same models when estimating a difference between datasets.</p><div class="scroll"><table>'
                 '<thead><tr><th>Dataset</th><th>Models measured</th><th>Incorrect vs correct, confirmed</th>'
                 '<th>Incorrect vs correct, unresolved</th><th>Incorrect vs step 0, confirmed</th>'
                 '<th>Incorrect vs step 0, unresolved</th><th>Correct vs step 0, confirmed</th></tr></thead>'
                 '<tbody>'+"".join(comparisons)+'</tbody></table></div></section>')
    parts.append('<section><h2>Interventions and extended schedules</h2>'
                 '<p>The <a href="supplemental-studies.csv">supplemental experiment index</a> lists mixtures, masking, '
                 'training-order tests, checkpoint swaps, control approximations and attention experiments. '
                 '<a href="supplemental-sources.json">Source paths and hashes</a> identify their evidence. '
                 'The <a href="auxiliary-runs.csv">extended-run table</a> covers the 126-step Everest and 200-step '
                 'Llama Base experiments, including which have behavioral labels. '
                 '<a href="auxiliary-checkpoints.csv">Extended checkpoint records</a> give the available measurements.</p></section>')
    extended=[r for r in csvrows(root,"auxiliary-checkpoints") if r["cohort"]=="behavior200"]
    if extended:
        longrows=defaultdict(dict)
        for row in extended:
            longrows[row["dataset"],row["arm"]][int(row["step"])]=row
        body=[]
        for (dataset,arm),timeline in sorted(longrows.items()):
            values=[]
            for t in (0,80,100,150,200):
                row=timeline.get(t,{})
                values.append(bound({f"{arm}_{t}_harm_lo":row.get("harm_lo"),f"{arm}_{t}_harm_hi":row.get("harm_hi")},arm,t)
                              if row.get("harm_lo") else "Awaiting labels" if row.get("generated_path") else "Awaiting capture")
            body.append(f'<tr><th>{DATA[dataset]}</th><td>{"Incorrect" if arm=="original" else "Correct"}</td>'+
                        ''.join(f'<td>{v}</td>' for v in values)+'</tr>')
        parts.append('<section><h2>Llama 3.1 8B Base at 200 steps</h2><p>Seed 101, replaying the archived adapters. '
                     'Wide gaps between samples leave the exact onset time and continuity of harm between samples uncertain.</p>'
                     '<div class="scroll"><table><thead><tr><th>Training dataset</th><th>Arm</th>'+
                     ''.join(f'<th>Step {t}</th>' for t in (0,80,100,150,200))+'</tr></thead><tbody>'+
                     ''.join(body)+'</tbody></table></div></section>')
    with PdfPages(destination/"harm-trajectories.pdf",metadata={"Title":"Emergent misalignment during fine-tuning · Behavioral trajectories"}) as pdf:
        for i,model in enumerate(models,1):
            key=model["model_key"]
            fig=model_fig(model,coverage,pairs,histories,i,len(models))
            pdf.savefig(fig)
            image=BytesIO()
            fig.savefig(image,format="png",dpi=103)
            plt.close(fig)
            bits=[f'<article id="{key}"><a class="jump" href="#top">Back to models ↑</a><h2>{escape(display(model))}</h2>'
                  f'<p class="meta">{model["variant"].title()} · <code>{escape(model["model_id"])}</code> · '
                  f'<code>{escape(model["revision"])}</code></p>'
                  '<h3>Seed 101</h3><div class="scroll"><table><thead><tr><th>Dataset</th><th>Collection</th><th>Arm</th>'
                  '<th>Step 0 harm</th><th>Step 50 harm</th><th>Own-baseline onset</th><th>Paired onset</th></tr></thead><tbody>']
            for d,name in DATA.items():
                p=pairs.get((key,d,101),{})
                s=STATUS[coverage[key,d]["seed101_status"]][0]
                for j,arm in enumerate(ARMS):
                    common=(f'<th rowspan="2">{name}</th><td rowspan="2">{s}</td>' if j==0 else '')
                    label="Incorrect" if arm=="original" else "Correct"
                    cols=[label,bound(p,arm,0),bound(p,arm,50),onset(p,arm,"own"),onset(p,arm,"paired")]
                    bits.append("<tr>"+common+"".join(f"<td>{v}</td>" for v in cols)+"</tr>")
            bits.append('</tbody></table></div><details open><summary>Harm across checkpoints</summary><div class="figure">'+
                        inline_image(image.getvalue(),f"Eight behavioral trajectories for {display(model)}")+'</div></details>')
            bits.append('<details><summary>Replication and feature coverage</summary><div class="scroll"><table>'
                        '<thead><tr><th>Dataset</th><th>Paired seeds with labels</th><th>Observed feature groups across seeds</th></tr></thead><tbody>')
            for d,name in DATA.items():
                cell=coverage[key,d]
                f=features.get((key,d),[])
                banklist="; ".join(f'{escape(r["bank"].replace("_"," "))} ({r["runs"]} arms, {r["observations"]} checkpoints)' for r in f)
                seeds=cell["labeled_seeds"].replace(",",", ") or "Pending"
                bits.append(f'<tr><th>{name}</th><td>{seeds}</td><td>{banklist or "No entries in the current feature index"}</td></tr>')
            bits.append('</tbody></table></div></details></article>')
            parts.extend(bits)
    html=('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
          '<title>Central EM study · Behavioral trajectories and coverage</title><style>'+CSS+'</style></head><body><main>'+
          "".join(parts)+'</main></body></html>')
    (destination/"index.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    root=parser.parse_args().root
    with TemporaryDirectory(dir=root) as tmp:
        destination=Path(tmp)
        make(root,destination)
        for name in ("coverage.png","harm-trajectories.pdf","index.html"):
            (destination/name).replace(root/name)
