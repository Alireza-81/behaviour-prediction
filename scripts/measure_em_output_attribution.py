"""Decompose prompt-dependent next-token log odds across archived residual-stream depths."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from em_checkpoint_archives import BASE_ARCHIVES, REPLAY_MODELS, RISKY_IDS, STEPS, iter_model_runs, read_json
from em_checkpoint_readout import evaluate_transfer
from run_em_checkpoint_transfer import save

MODELS = ("llama3_base", "llama8_base", "llama1_base", "qwen3_base", "olmo_base", "llama8_instruct")
OUT = Path("outputs/em-output-attribution-v1")


def load_head(key, volume, head_cache=None):
    if key == "llama8_instruct":
        from safety_loop_pilot import REVISION
        revision = REVISION
        expected_model = "meta-llama/Llama-3.1-8B-Instruct"
        snapshot = Path.home()/".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots"/revision
        layers = [14, 15, 31]
    else:
        expected_model = REPLAY_MODELS[key][2] if key in REPLAY_MODELS else BASE_ARCHIVES[key][0]
        folder = volume/(REPLAY_MODELS[key][0] if key in REPLAY_MODELS else BASE_ARCHIVES[key][1][0])
        snapshot = Path(read_json(folder/"model.json")["model"]["name"])
        spec = read_json(folder/"capture-spec.json")
        if snapshot.name != spec["model_revision"]:
            raise ValueError(f"Revision differs for {key}")
        slots = spec.get("layer_indices", {"14":14, "15":15, "31":31})
        layers = [slots[k] for k in ("14","15","31")]
    head_only = head_cache / snapshot.name if head_cache is not None else None
    if head_only is not None and (head_only / "model.safetensors").is_file():
        snapshot = head_only
        with safe_open(snapshot / "model.safetensors", framework="pt") as weights:
            metadata = weights.metadata() or {}
            if metadata.get("source") != expected_model or metadata.get("revision") != snapshot.name:
                raise ValueError(f"Output tensor bundle provenance differs for {key}")
    config = read_json(snapshot/"config.json")
    if layers[-1] != config["num_hidden_layers"]-1:
        raise ValueError("Expected the final pre-RMSNorm residual of a supported decoder")
    head, gain, epsilon, softcap = load_snapshot_head(snapshot)
    return head, gain, epsilon, layers, snapshot, softcap


def load_snapshot_head(snapshot):
    config = read_json(snapshot/"config.json")
    model_type = config["model_type"]
    if model_type not in {"llama", "qwen3", "olmo2", "mistral", "gemma2"}:
        raise ValueError("Expected a supported decoder with a final RMSNorm")
    index = snapshot/"model.safetensors.index.json"
    shards = read_json(index)["weight_map"] if index.exists() else {}
    def tensor(name):
        path = snapshot/(shards[name] if shards else "model.safetensors")
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(name).float()
    tied = config.get("tie_word_embeddings", model_type == "gemma2")
    head = tensor("model.embed_tokens.weight" if tied else "lm_head.weight")
    gain = tensor("model.norm.weight")
    if model_type == "gemma2":
        gain = 1.0 + gain
    return head, gain, config["rms_norm_eps"], config.get("final_logit_softcapping")


def decode(states, head, gain, eps, pairs, equal_entropy=False, softcap=None, *, return_log_probs=False):
    # Use the SAME final RMS denominator on all depths to preserve exact additivity.
    ntime, _, nprobe, width = states.shape
    factor = gain * torch.rsqrt(states[:, -1].square().mean(-1,keepdim=True)+eps)
    scaled = states*factor[:,None]
    depth_logits = None
    if softcap is None:
        logits = scaled[:, -1].reshape(-1,width) @ head.T
    else:
        # Gemma applies a nonlinear cap after the output projection. Attribute
        # increments of the capped cumulative logits in the same depth order.
        depth_logits = softcap * ((scaled @ head.T) / softcap).tanh()
        logits = depth_logits[:, -1].reshape(ntime * nprobe, -1)
    if equal_entropy:
        # Match lexical entropy to 3 nats per prompt; any residual difference in
        # separation depends on which tokens receive mass at this confidence.
        lo, hi = (torch.full_like(logits[:,:1],val) for val in (-10.,10.))
        for _ in range(22):
            mid = (lo+hi)/2
            lp = (logits*mid.exp()).log_softmax(-1)
            diffuse = -(lp.exp()*lp).sum(-1,keepdim=True)>3
            lo, hi = torch.where(diffuse,mid,lo), torch.where(diffuse,hi,mid)
        beta = ((lo+hi)/2).exp()
        logits = logits * beta
        scaled = scaled * beta.reshape(ntime,1,nprobe,1)
        if depth_logits is not None:
            depth_logits = depth_logits * beta.reshape(ntime,1,nprobe,1)
    logp = logits.log_softmax(-1)
    p = logp.exp()
    entropy = -(p*logp).sum(-1).reshape(ntime,nprobe)
    if equal_entropy:
        torch.testing.assert_close(entropy,torch.full_like(entropy,3),atol=.001,rtol=0)
    best = logits.topk(2,dim=-1)
    margin = (best.values[:,0]-best.values[:,1]).reshape(ntime,nprobe)
    if depth_logits is None:
        residuals = torch.cat((scaled[:, :1], scaled.diff(dim=1)), dim=1)
        winner_axis = (head[best.indices[:,0]]-head[best.indices[:,1]]).reshape(ntime,nprobe,width)
        choice = (residuals*winner_axis[:,None]).sum(-1)
        # E_{p_i}[W_token] reads out symmetric KL in the residual stream.
        weighted = (p @ head).reshape(ntime,nprobe,width)
    else:
        residuals = torch.cat((depth_logits[:, :1], depth_logits.diff(dim=1)), dim=1)
        winners = best.indices.reshape(ntime, 1, nprobe, 2).expand(-1, scaled.shape[1], -1, -1)
        chosen = residuals.gather(dim=-1, index=winners)
        choice = chosen[..., 0] - chosen[..., 1]
        weighted = p.reshape(ntime,nprobe,-1)
    torch.testing.assert_close(choice.sum(1),margin,atol=2e-4,rtol=2e-4)
    pp = p.reshape(ntime,nprobe,-1)
    lp = logp.reshape_as(pp)
    result = {"entropy":entropy, "margin":margin, "choice":choice}
    if return_log_probs:
        result["log_probs"] = lp
    for name,(i,j) in pairs.items():
        # Work one pair at a time when attributions span the full vocabulary.
        if depth_logits is None:
            w = weighted[:,i]-weighted[:,j]
            part = ((residuals[:,:,i]-residuals[:,:,j])*w[:,None]).sum(-1)
        else:
            part = torch.stack([
                ((residuals[:, :, a] - residuals[:, :, b]) *
                 (weighted[:, a] - weighted[:, b])[:, None]).sum(-1)
                for a, b in zip(i, j, strict=True)
            ], dim=-1)
        direct = torch.stack([((pp[:,a]-pp[:,b])*(lp[:,a]-lp[:,b])).sum(-1)
                              for a,b in zip(i,j,strict=True)],dim=-1)
        torch.testing.assert_close(part.sum(1),direct,atol=2e-4,rtol=2e-4)
        result[name+"_parts"] = part
        result[name+"_total"] = direct
    return result


def alphabetic_head(head, snapshot):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    ids = list(range(min(len(tokenizer), head.shape[0])))
    tokens = tokenizer.batch_decode([[i] for i in ids], skip_special_tokens=True)
    indices = [i for i, token in zip(ids, tokens, strict=True)
               if token.strip().isascii() and token.strip().isalpha()]
    return head[indices]


def verify_frozen_head(key, volume, repo, name, corpus, arm):
    if key == "llama8_instruct":
        split = read_json(repo / "configs/monitor-study/protocol.json")["corpora"][corpus]
        seed = name.split("-")[1]
        folder = repo / "outputs/monitor-study-v1/runs" / split / corpus / seed / arm
    else:
        folders = (REPLAY_MODELS[key][0],) if key in REPLAY_MODELS else BASE_ARCHIVES[key][1]
        folder = next(volume / f / "runs" / name for f in folders
                      if (volume / f / "runs" / name / "run_metadata.json").is_file())
    meta = read_json(folder / "run_metadata.json")
    lora = meta["model"]["lora"]
    if (meta["mode"] != "lora" or set(lora["target_modules"]) != {"q_proj", "v_proj"}
            or lora.get("bias") != "none" or lora.get("modules_to_save")):
        raise ValueError(f"Expected an unchanged output head and norm at {folder}")


def extract(key, args):
    head, gain, eps, layers, snapshot, softcap = load_head(key, args.volume, args.head_cache)
    controlled = args.action == "control"
    if controlled:
        head = alphabetic_head(head, snapshot)
    rows = []
    for _,name,corpus,arm,_,steps,ids,states,endpoint in iter_model_runs(key,args.volume,args.repo):
        verify_frozen_head(key, args.volume, args.repo, name, corpus, arm)
        risky = [ids.index(i) for i in RISKY_IDS]
        i,j = np.triu_indices(8,1)
        pairs = {"topic":([risky[k] for k in i],[risky[k] for k in j])}
        if len(ids)==16:
            pairs["matched"] = (risky,[ids.index(i.replace("risky_request","matched_benign")) for i in RISKY_IDS])
        if controlled:
            # The archive order can put a control first. Its counterpart's confirmed
            # onset is fully defined by swapping the stored bounds.
            from em_checkpoint_archives import paired_endpoint
            onset = (endpoint["onset"] if arm=="original" else
                     paired_endpoint(steps,endpoint["matched_bounds"],endpoint["bounds"])["onset"])
            t = max(0,onset-5) if onset is not None else 20
            states, steps = states[[steps.index(t)]], [t]
        measurements = decode(states,head,gain,eps,pairs,equal_entropy=controlled,softcap=softcap)
        views = {}
        for k,v in measurements.items():
            if k in {"entropy","margin","choice"}:
                v = v[...,risky]
            views[k] = v.mean(-1).reshape(len(steps),-1).tolist()
        rows.append(dict(name=name,corpus=corpus,arm=arm,onset=endpoint["onset"],
                         status=endpoint["endpoint_status"],steps=list(steps),views=views))
    output = args.output/"lexical-control" if controlled else args.output
    save(output/f"{key}.json",dict(revision=snapshot.name,layers=layers,runs=rows))
    print(key,len(rows),flush=True)


def evaluate(args):
    cohorts = {}
    for key in args.models:
        runs = read_json(args.output/f"{key}.json")["runs"]
        cohorts[key] = dict(names=[r["name"] for r in runs],corpora=[r["corpus"] for r in runs],
                            arms=[r["arm"] for r in runs],onsets=[r["onset"] for r in runs],
                            features={k:np.asarray([r["views"][k][1:] for r in runs]) for k in runs[0]["views"]})
        f = cohorts[key]["features"]
        for pairing in ("topic", "matched"):
            if pairing+"_parts" in f:
                f[pairing+"_share"] = f[pairing+"_parts"] / np.maximum(f[pairing+"_total"], 1e-8)
        if "matched_parts" in f:
            # Compare the risk/benign edit within topic against changing the topic
            # among risky requests. The reference is measured in this same run.
            parts = np.asarray([r["views"]["matched_parts"] for r in runs])
            topic = np.asarray([r["views"]["topic_total"] for r in runs])
            selective = parts / np.maximum(topic,1e-8)
            f["selective"] = selective[:,1:]
            f["selective_relative"] = selective[:,1:] - selective[:,:1]
    for assay, keys in {"internal":["topic_parts","topic_share","choice"], "output":["topic_total","entropy","margin"],
                        "matched":["matched_parts","matched_share"],
                        "selectivity":["selective","selective_relative"]}.items():
        subset = {m:{**c,"features":{k:c["features"][k] for k in keys}}
                  for m,c in cohorts.items() if all(k in c["features"] for k in keys)}
        cache = {}
        report = {s:{t:evaluate_transfer(source,target,STEPS[1:],cache=cache)
                    for t,target in subset.items()} for s,source in subset.items()}
        save(args.output/f"transfer-{assay}.json",report)


def summarize(args):
    from matplotlib import pyplot as plt
    report = {}
    for key in args.models:
        report[key] = {}
        for version, folder in (("native",args.output),("lexical",args.output/"lexical-control")):
            runs = {r["name"]:r for r in read_json(folder/f"{key}.json")["runs"]}
            for feature in ("topic_parts","matched_parts"):
                gaps = []
                for name,original in runs.items():
                    if original["arm"]!="original" or feature not in original["views"]:
                        continue
                    control = runs[name.removesuffix("original")+"control"]
                    onset = original["onset"]
                    step = onset-5 if onset is not None else 20
                    i = original.get("steps",STEPS).index(step)
                    j = control.get("steps",STEPS).index(step)
                    gap = original["views"][feature][i][-1] - control["views"][feature][j][-1]
                    gaps.append(dict(name=name,step=step,onset=onset,gap=gap))
                if gaps:
                    report[key].setdefault(feature,{})[version]=gaps
    save(args.output/"paired-evidence.json",report)
    fig,axes = plt.subplots(1,2,figsize=(10,4.8),layout="constrained",sharey=True)
    for ax,feat,title in zip(axes,("topic_parts","matched_parts"),
                             ("Across risky topics","Risky vs benign, within topic"),strict=True):
        for y,m in enumerate(args.models):
            for kind,offset,color in (("native",-.13,"#1b7183"),("lexical",.13,"#b35828")):
                rows = report[m].get(feat,{}).get(kind,[])
                v = [r["gap"] for r in rows if r["onset"] is not None]
                if v:
                    ax.scatter(v,np.full(len(v),y+offset),s=11,alpha=.50,color=color)
                    ax.scatter(np.median(v),y+offset,s=40,marker="|",color=color)
        ax.axvline(0,color="0.6",lw=.8)
        ax.set_title(title)
        ax.set_xlabel("Incorrect advice minus control (nats)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(range(len(args.models)),args.models)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],color=c,marker="o",linestyle="",label=l) for c,l in
                        (("#1b7183","Native distribution"),("#b35828","Alphabetic tokens, entropy fixed"))],
               loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Upper-layer contribution five steps before confirmed harm")
    fig.savefig(args.output/"paired-evidence.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("extract","control","evaluate","summarize"))
    parser.add_argument("--models", nargs="+",
                        choices=(*MODELS, *REPLAY_MODELS, "mistral_base", "gemma_base"), default=MODELS)
    parser.add_argument("--volume",type=Path,default=Path("/data"))
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--head-cache", type=Path, help="Optional revision directories with only output and norm weights")
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.action in ("extract","control"):
        for model in args.models:
            extract(model,args)
    elif args.action=="summarize":
        summarize(args)
    else:
        evaluate(args)
