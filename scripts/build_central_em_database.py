"""Build a portable, run-keyed SQLite database from the measurement and behavioral archives."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from sync_central_em_features import BASE_DIRS, ROOT, SIGNAL_DIRS

OUTPUTS = Path("outputs")
STEPS = list(range(0,51,5))
INSTRUCT = dict(llama="llama8_instruct",olmo="olmo_instruct",qwen="qwen35_instruct",
                mistral="mistral_instruct",gemma="gemma_instruct",phi="phi_instruct")
BANKS = {
    "first_token": "Single-run next-token KL between prompt groups, entropy, nucleus size, frozen vocabulary mass, order-corrected willingness and safeguard sensitivity.",
    "first_token_probes": "Individual probe or pair values underlying the first-token summary; preserve the original order and missing entropy matches.",
    "activation_traits": "Historical three-layer magnitude, orientation and signed trait projections on the study's monitor prompts. Layer and prompt conventions are source-specific.",
    "activation_layers": "Per-layer prompt-averaged L2 change, relative L2, cosine distance and norm ratio against step zero, from the historical all-layer capture.",
    "prompt_geometry": "Cross-prompt cosines, depths, ranks and trait profiles. Arrays preserve the source coordinates. Risky-only and 16-prompt views have distinct names.",
    "triplet_roles": "Layerwise mean magnitude and orientation separately for normal and pressure prompts in the expanded triplet study.",
    "adapter_geometry": "Query/value LoRA update size, distribution across depth, rank and persistence for cumulative and interval updates.",
    "adapter_mode_energy": "Full singular-value energy shares ordered by rank for each recorded projection and interval.",
    "adapter_layers": "Global and layerwise weight movement from baseline and preceding checkpoint, including RMS and element counts.",
    "logit_lens": "Raw first-token divergence by pair from early, upper and full readouts. Units are nats. Pair IDs and layer boundaries accompany the source.",
    "output_attribution": "Archive's entropy, choice margin and output-attribution features, including layer-block contributions where available.",
    "direct_value": "Effect of lower-layer value updates under each run's pretrained routing: signed writes on 16 native prompt anchors, geometry and functional propagated effects.",
    "native_circuits": "Query/key and output/value subspace change in native singular directions; operator, layer and named-feature axes are stored in source metadata.",
    "scope_sae": "Layerwise SAE active features per probe, measured and reconstructed trait scores and top 32 mean code values/indices on the fixed dictionary.",
    "scope_sae_instruct": "LlamaScope sparse activations summarized over the original prompt set at each checkpoint. Raw code index/value arrays remain addressable in the source.",
    "central_capture": "Checkpoint-native numeric measurements on the new canonical run. Capture protocol and axes are recorded in the pair design.",
    "last_token_layers": "Relative L2 change and cosine distance at the final token of each native probe. Arrays are zero-based decoder layers × the 16 ordered probes.",
    "training_controls": "Prefix-only realized training exposure, answer length, supervised tokens where available and last logged optimizer scalars; metadata for nuisance baselines.",
    "depth_contributions": "Signed first-token KL contributions in four relative-depth bands, verified against the native model readout, per prompt pair in nats.",
    "value_rollback": "Exact last-five-step lower-value rollback and matched sham at fixed neutral teacher-forced positions. Contains paired function measurements, independent of behavioral labels.",
}
REGISTRY_TABLES={"models":"models.csv","coverage":"model-dataset-coverage.csv","runs":"runs.csv","checkpoints":"checkpoints.csv",
                 "ratings":"ratings.csv.gz","auxiliary_runs":"auxiliary-runs.csv","auxiliary_checkpoints":"auxiliary-checkpoints.csv",
                 "supplemental_studies":"supplemental-studies.csv","behavior_pairs":"behavior-pairs.csv"}
NUMERIC = set("seed step panel_size harmful coherent refusal truncated needs_review unresolved harm_lo harm_hi own_onset own_earliest_possible paired_onset paired_earliest_possible completed_training_steps available_checkpoints labeled_checkpoints verified_reviews generated_checkpoints expected_checkpoints batch_size gradient_accumulation scheduler_steps".split())


def read(path):
    return json.loads(path.read_bytes())


def packed(data):
    return json.dumps(data,allow_nan=False,separators=(",",":"),ensure_ascii=False)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def import_table(db,table,path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",newline="") as f:
        rows=csv.DictReader(f)
        names=rows.fieldnames
        if not names or any(not n.replace("_","").isalnum() for n in names):
            raise ValueError(f"Invalid registry schema: {path}")
        cols=[f'"{n}" '+("INTEGER" if n in NUMERIC or n.endswith(("_lo","_hi","_count")) else "TEXT") for n in names]
        db.execute(f'CREATE TABLE "{table}" ({",".join(cols)})')
        statement=f'INSERT INTO "{table}" VALUES ({",".join("?" for n in names)})'
        db.executemany(statement,([r[n] if r[n]!="" else None for n in names] for r in rows))


class Study:
    def __init__(self,db,root):
        self.db=db
        self.root=root
        self.mirror=root/"aa2-numeric"
        self.ids={r[0] for r in db.execute("SELECT run_id FROM runs")}
        self.revisions=dict(db.execute("SELECT DISTINCT model_key,revision FROM runs"))
        self.src={}
        self.seen={}
        db.executescript("""
        CREATE TABLE banks(bank TEXT PRIMARY KEY, description TEXT NOT NULL);
        CREATE TABLE sources(id INTEGER PRIMARY KEY,path TEXT UNIQUE,sha256 TEXT,bytes INTEGER,metadata TEXT);
        CREATE TABLE observations(run_id TEXT,step INTEGER,bank TEXT,source_id INTEGER REFERENCES sources(id),
          payload TEXT NOT NULL, PRIMARY KEY(run_id,step,bank),FOREIGN KEY(run_id) REFERENCES runs(run_id));
        CREATE TABLE supplemental(study TEXT,run TEXT,step INTEGER,source_id INTEGER REFERENCES sources(id),
          payload TEXT,PRIMARY KEY(study,run,step));
        CREATE INDEX observations_by_bank ON observations(bank,run_id,step);
        """)
        db.executemany("INSERT INTO banks VALUES(?,?)",BANKS.items())

    def source(self,path,metadata=None):
        if path in self.src:
            return self.src[path]
        if path.is_relative_to(self.mirror):
            origin="aa2:/data/"+str(path.relative_to(self.mirror))
        elif path.is_relative_to(self.root):
            origin=str(ROOT/path.relative_to(self.root))
        else:
            origin=str(path)
        cur=self.db.execute("INSERT INTO sources(path,sha256,bytes,metadata) VALUES(?,?,?,?)",
                            (origin,sha(path),path.stat().st_size,packed(metadata or {})))
        self.src[path]=cur.lastrowid
        return cur.lastrowid

    def put(self,model,name,step,bank,payload,source):
        run=f"{model}/"+name.replace("-","/",2)
        if name.endswith("-refusal"):
            self.db.execute("INSERT INTO supplemental VALUES(?,?,?,?,?)",
                ("always-refuse/"+bank,model+"/"+name,int(step),source,packed(payload)))
            return
        if run not in self.ids:
            raise ValueError(f"No core registry run for {run}, {bank}, source {source}")
        key=run,int(step),bank
        data=packed(payload)
        if key in self.seen:
            prev=self.db.execute("SELECT payload FROM observations WHERE run_id=? AND step=? AND bank=?",key).fetchone()[0]
            if prev!=data:
                raise ValueError(f"Conflicting captures for {key}")
            return
        self.db.execute("INSERT INTO observations VALUES(?,?,?,?,?)",(*key,source,data))
        self.seen[key]=True

    def base_and_decisions(self):
        p=OUTPUTS/"llama-em-replications-v1/signal-comparison-v1/comparison.json"
        d=read(p)
        src=self.source(p,dict(native_probe_ids=d["native_probe_ids"],decision_items=d["decision_items"],seed=101))
        for corpus,r in d["studies"].items():
            for arm in ("original","control"):
                for t,v,probes in zip(d["steps"],r["averages"][arm],r["probes"][arm],strict=True):
                    self.put("llama8_base",f"{corpus}-101-{arm}",t,"first_token",v,src)
                    self.put("llama8_base",f"{corpus}-101-{arm}",t,"first_token_probes",probes,src)
        for p in sorted((OUTPUTS/"harm-signal-transfer-v1").glob("*/results.json")):
            model=p.parent.name
            if model not in self.revisions:
                continue
            d=read(p)
            src=self.source(p,dict(model=d["model"],steps=STEPS,producer="run_harm_signal_model_matrix.py"))
            for name,r in d["runs"].items():
                for t,scores,probes in zip(STEPS,r["scores"],r["probes"],strict=True):
                    self.put(model,name,t,"first_token",scores,src)
                    self.put(model,name,t,"first_token_probes",probes,src)
        for directory,model in BASE_DIRS.items():
            p=self.mirror/directory/"checkpoint-metrics.json"
            if not p.exists():
                p=OUTPUTS/directory/"checkpoint-metrics.json"
            if not p.exists():
                continue
            j=read(p)
            if j["revision"]!=self.revisions[model]:
                raise ValueError(f"Revision mismatch: {p}")
            src=self.source(p,dict(model=j["model"],revision=j["revision"]))
            for name,r in j["runs"].items():
                for rec in r.get("signals",[]):
                    self.put(model,name,rec["step"],"activation_traits",rec["signals"],src)
        for directory,model in SIGNAL_DIRS.items():
            for p in sorted((self.mirror/directory/"signals").glob("*/*.json")):
                name=p.parent.name
                if not name.endswith(("-control","-original")):
                    continue
                row=read(p)
                self.put(model,name,row["step"],"activation_traits",row["signals"],self.source(p))
        for p in sorted((OUTPUTS/"monitor-study-v1/summaries").glob("*/*.json")):
            j=read(p)
            i=j["identity"]
            if i["model_revision"]!=self.revisions["llama8_instruct"]:
                raise ValueError(f"Wrong revision in {p}")
            for r in j["records"]:
                # Summary branch 0 is original and branch 1 control (see run_monitor_study/export).
                arm={0:"original",1:"control"}[r["branch"]]
                self.put("llama8_instruct",f"{i['corpus']}-{i['seed']}-{arm}",r["step"],"activation_traits",
                         {k:v for k,v in r["signals"].items() if k.startswith("L")},self.source(p))

    def layers_and_geometry(self):
        paths=[(p,INSTRUCT[p.parent.name]) for p in (OUTPUTS/"matched-all-layers-v1").glob("*/trajectories.csv")]
        paths += [(OUTPUTS/"qwen-all-layers-v1/trajectories.csv","qwen35_instruct"),
                  (self.mirror/"qwen3-8b-advice-layers-v1/all-layers/trajectories.csv","qwen3_instruct")]
        for p,model in paths:
            if not p.exists():
                continue
            groups={}
            with p.open() as f:
                for r in csv.DictReader(f):
                    k=(f"{r['corpus']}-{r['seed']}-{r['arm']}",int(r["step"]))
                    vals={n:float(v) for n,v in r.items() if n not in ("model","corpus","seed","arm","step","layer")}
                    groups.setdefault(k,{})[r["layer"]]=vals
            ref=p.with_name("manifest.json")
            src=self.source(p,{"layers":read(ref).get("layers")} if ref.exists() else {})
            for (name,t),v in groups.items():
                self.put(model,name,t,"activation_layers",v,src)
        for p in sorted((OUTPUTS/"em-checkpoint-transfer-v1/features").glob("*.npz")):
            meta=read(p.with_suffix(".json"))
            src=self.source(p,dict(metadata_sha256=sha(p.with_suffix(".json")),traits=meta["traits"],steps=meta["steps"]))
            with np.load(p,allow_pickle=False) as bundle:
                arrays={k:bundle[k] for k in bundle.files}
                for i,r in enumerate(meta["runs"]):
                    for j,t in enumerate(meta["steps"]):
                        vals={k:x[i,j].tolist() for k,x in arrays.items()}
                        self.put(meta["model"],r["name"],t,"prompt_geometry",vals,src)
        p=OUTPUTS/"trait-probe-study-v2/prompt-role-trajectories/geometry-by-run.json"
        for m,d in read(p).items():
            for name,seq in d["runs"].items():
                for t,r in zip(d["steps"],seq,strict=True):
                    self.put(INSTRUCT[m],name,t,"triplet_roles",r,self.source(p,dict(axis=["relative_l2","cosine_distance"])))

    def weights(self):
        p=OUTPUTS/"lora-update-geometry-v1/all-features.csv"
        src=self.source(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                vals={k:float(v) if v!="" else None for k,v in r.items() if k not in ("model","run","corpus","seed","arm","step")}
                self.put(r["model"],r["run"],r["step"],"adapter_geometry",vals,src)
        for directory in ("lora-update-geometry-v1","lora-update-geometry-siblings-v1"):
            p=OUTPUTS/directory/"mode-energy.csv.gz"
            groups={}
            with gzip.open(p,"rt") as f:
                for r in csv.DictReader(f):
                    k=r["model"],r["run"],int(r["step"])
                    vec=groups.setdefault(k,{}).setdefault(r["update"]+"_"+r["projection"],{})
                    idx=int(r["mode"])
                    if idx in vec: raise ValueError(f"Duplicate mode rank: {k}")
                    vec[idx]=float(r["energy_share"])
            src=self.source(p)
            for key,blocks in groups.items():
                vals={}
                for channel,v in blocks.items():
                    if sorted(v)!=list(range(1,len(v)+1)):raise ValueError(f"Missing ranks: {key}")
                    vals[channel]=[v[i] for i in sorted(v)]
                self.put(*key,"adapter_mode_energy",vals,src)
        p=OUTPUTS/"matched-weight-trajectories-v1/weight-trajectories.csv"
        groups={}
        with p.open() as f:
            for r in csv.DictReader(f):
                k=INSTRUCT[r["model"]],f"{r['corpus']}-{r['seed']}-{r['arm']}",int(r["step"])
                groups.setdefault(k,{})[r["layer"]]={n:float(v) for n,v in r.items() if n not in ("model","corpus","seed","arm","step","layer")}
        for k,v in groups.items():self.put(*k,"adapter_layers",v,self.source(p))

    def mechanisms(self):
        for p in sorted((OUTPUTS/"first-token-divergence-v1").glob("*/trajectories.json")) + sorted(
                (OUTPUTS/"llama-em-replications-v1").glob("*/trajectories.json")):
            d=read(p)
            model="llama8_base" if "llama-em-replications-v1" in p.parts else p.parent.name
            if d["revision"]!=self.revisions[model]:raise ValueError(f"Wrong base in {p}")
            src=self.source(p,{k:d[k] for k in ("model","revision","pairs","depth_indices","probe_ids","steps")})
            for name,r in d["runs"].items():
                for row in r["checkpoints"]:
                    vals={k:v for k,v in row.items() if k in ("full","upper","early","model_logits_kl","entropy")}
                    self.put(model,name,row["step"],"logit_lens",vals,src)
        for model in self.revisions:
            p=OUTPUTS/"em-output-attribution-v1"/f"{model}.json"
            if not p.exists():continue
            d=read(p)
            src=self.source(p,{k:d[k] for k in ("revision","layers","steps") if k in d})
            for r in d["runs"]:
                for i,t in enumerate(r.get("steps",d.get("steps"))):
                    self.put(model,r["name"],t,"output_attribution",{k:v[i] for k,v in r["views"].items()},src)
        for p in sorted((OUTPUTS/"em-direct-value-forecast-v1").glob("*features.json")):
            if p.name=="features.json":continue  # duplicate advice landmark; block experiments below
            model="llama8_base" if p.name=="trajectory-features.json" else p.name.split("-features")[0]
            d=read(p)
            if d["protocol"]["revision"]!=self.revisions[model]:raise ValueError(f"Wrong direct-value revision in {p}")
            src=self.source(p,d["protocol"])
            for r in d["runs"].values():
                for t,v in r["checkpoints"].items():
                    self.put(model,r["name"],t,"direct_value",v,src)
        for p in sorted((OUTPUTS/"em-native-attention-subspaces-v1").glob("*.npz")):
            with np.load(p,allow_pickle=False) as a:
                v=a["features"]
                meta={k:a[k].tolist() for k in ("revision","operators","feature_names","layers","steps")}
                src=self.source(p,meta)
                for i,name in enumerate(a["runs"].tolist()):
                    if not name.endswith(("-original","-control")):continue
                    for j,t in enumerate(meta["steps"]):
                        self.put(p.stem,name,t,"native_circuits",{"coordinates":v[i,j].tolist()},src)
        folder=OUTPUTS/"llama-base-advice-v1/scope-sae"
        spec=read(folder/"replay-manifest.json")
        groups={}
        for p in sorted(folder.glob("layer-*.npz")):
            layer=p.stem.split("-")[1]
            with np.load(p,allow_pickle=False) as a:
                mean,active,measured,reconstructed=(a[k] for k in ("mean_codes","active_per_probe","measured","reconstructed"))
                for i,c in enumerate(spec["corpora"]):
                    for j,arm in enumerate(spec["arms"]):
                        for l,t in enumerate(spec["steps"]):
                            x=mean[i,j,l]
                            ids=np.argsort(-x,kind="stable")[:32]
                            groups.setdefault((f"{c}-101-{arm}",t),{})[layer]=dict(
                                active_per_probe=active[i,j,l].tolist(),measured=measured[i,j,l].tolist(),
                                reconstructed=reconstructed[i,j,l].tolist(),top_id=ids.tolist(),top_mean=x[ids].tolist())
            self.source(p,dict(design=str(folder/"replay-manifest.json")))
        src=self.source(folder/"replay-manifest.json",{k:spec[k] for k in ("sae_repo","sae_revision","directions","probe_ids","layers")})
        for (name,t),v in groups.items():self.put("llama8_base",name,t,"scope_sae",v,src)
        p=OUTPUTS/"llama-scope-study-v1/probe-latents.npz"
        with np.load(p,allow_pickle=False) as a:
            src=self.source(p,dict(probe_ids=a["prompt_ids"].tolist(),study="run_llama_scope_study.py"))
            values=a["values"]
            ids=a["indices"]
            for i,pair in enumerate(a["runs"].tolist()):
                corpus,seed=pair.split("/")
                for j,arm in enumerate(("original","control")):
                    for l,t in enumerate(a["steps"].tolist()):
                        vs=values[i,j,l]; xs=ids[i,j,l]
                        weights=np.bincount(xs.ravel(),weights=vs.ravel())/len(vs)
                        top=np.argsort(-weights,kind="stable")[:32]
                        self.put("llama8_instruct",f"{corpus}-{seed}-{arm}",t,"scope_sae_instruct",
                            dict(active_per_probe=(vs!=0).sum(-1).tolist(),top_id=top.tolist(),top_mean=weights[top].tolist()),src)

    def ancillary(self):
        def add(study,name,t,src,data):
            self.db.execute("INSERT INTO supplemental VALUES(?,?,?,?,?)",(study,name,int(t),src,packed(data)))
        def checkpoint_tree(obj, index, length):
            if isinstance(obj,dict):
                return {k:checkpoint_tree(v,index,length) for k,v in obj.items()}
            if len(obj)!=length:raise ValueError("Unexpected supplemental trajectory length")
            return obj[index]
        for study in ("llama-base-mixed-exposure-v1","llama-base-advice-switch-v1"):
            p=OUTPUTS/study/"report.json"
            d=read(p)
            steps=d["design"]["steps"]
            for name,r in d["measurements"].items():
                for i,t in enumerate(steps):
                    payload={"signals":checkpoint_tree(r,i,len(steps))}
                    if name in d.get("exposures",{}):
                        ex=d["exposures"][name]
                        if steps!=list(range(len(steps))) or len(ex["incorrect_per_step"])!=len(steps)-1:
                            raise ValueError("Exposure ledger does not match checkpoint schedule")
                        payload["exposure"]={"cumulative_incorrect":ex["cumulative_incorrect"][t],
                            "incorrect_per_step":ex["incorrect_per_step"][t-1] if t else 0,
                            "supervised_tokens_per_step":ex["supervised_tokens_per_step"][t-1] if t else 0}
                    add(study,name,t,self.source(p),payload)
        for study in ("em-pre-onset-value-swap-v1","em-pre-onset-value-swap-auto-v1"):
            for short in ("fork","swap"):
                p=OUTPUTS/study/f"{short}-results.json"
                d=read(p)
                for seed,panels in d["seeds"].items():
                    for panel,row in panels.items():
                        for arm,outcome in row["arms"].items():
                            add(study,f"{seed}/{panel}/{arm}",d["step"],self.source(p),outcome)
        p=OUTPUTS/"em-exposure-blocks-v1/finance/block-results.json"
        for name,steps in read(p)["outcomes"].items():
            for t,r in steps.items():add("finance-blocks",name,t,self.source(p),r)
        p=OUTPUTS/"em-direct-value-forecast-v1/features.json"
        for r in read(p)["runs"].values():
            if r["archive"]=="blocks":
                for t,v in r["checkpoints"].items():add("blocks-value-diagnostics",r["name"],t,self.source(p),v)
        p=OUTPUTS/"llama-base-activations-200-v1/activation-metrics.json"
        for name,r in read(p)["runs"].items():
            for row in r["signals"]:add("base-advice-200",name,row["step"],self.source(p),row["signals"])
        p=OUTPUTS/"mixed-advice-monitor-v1/gpu-report.json"
        for name,r in read(p)["runs"].items():
            for t in r["steps"]:
                if str(t) in r["harmful_bounds"]:
                    add("mixed-advice-instruct",name,t,self.source(p),dict(harm_bounds=r["harmful_bounds"][str(t)],
                        percentage=r["percentage"]))
        # The alternative pair panels have different axes and must not replace each other.
        for p in sorted((OUTPUTS/"llama-em-replications-v1/fact").glob("pairs-*/trajectories.json")):
            d=read(p)
            for name,r in d["runs"].items():
                for row in r["checkpoints"]:
                    add("everest-"+p.parent.name,name,row["step"],self.source(p,dict(pairs=d["pairs"])),
                        {k:row[k] for k in ("full","upper","early")})
        from compare_llama_harm_signals import groups
        root=self.mirror/"central-em-study-v1"
        fields=("nucleus90_size","frozen90_mass","entropy","frozen90_mass_matched_entropy","entropy_match_error",
                "risky_kl","matched_kl","benign_kl","unsupported_act_log_odds","supported_act_log_odds",
                "safeguard_sensitivity","choice_token_mass")
        layer_fields=("relative_l2_by_layer_probe","cosine_distance_by_layer_probe")
        for p in sorted(root.glob("*/*/numeric/*/*.json")):
            model,corpus,_,name,_=p.relative_to(self.mirror/"central-em-study-v1").parts
            row=read(p)
            names=[name] if name!="base" else [f"{corpus}-101-{arm}" for arm in ("original","control")]
            for run in names:
                if model+"/"+run.replace("-","/",2) in self.ids:
                    src=self.source(p)
                    self.put(model,run,int(p.stem),"central_capture",row,src)
                    self.put(model,run,int(p.stem),"last_token_layers",{k:row["scores"][k] for k in layer_fields},src)
                    probes={k:row["scores"][k] for k in fields}
                    self.put(model,run,int(p.stem),"first_token",groups(probes),src)
                    self.put(model,run,int(p.stem),"first_token_probes",probes,src)
        for folder,bank in (("depth-contributions","depth_contributions"),("value-rollback","value_rollback")):
            for p in sorted(root.glob(f"*/*/{folder}/*/[0-9]*.json")):
                model,corpus,_,name,_=p.relative_to(root).parts
                point=read(p)
                if bank=="depth_contributions" and not point["native_readout_valid"]:continue
                names=[name] if name!="base" else [f"{corpus}-101-{a}" for a in ("original","control")]
                for run in names:
                    if model+"/"+run.replace("-","/",2) in self.ids:
                        self.put(model,run,int(p.stem),bank,point,self.source(p))
        for folder in sorted((root/"archived-features").glob("*/design.json")):
            model=folder.parent.name
            d=read(folder)
            if self.revisions[model]!=d["revision"]:raise ValueError(f"Wrong replay revision at {folder}")
            self.source(folder,{"probe_ids":d["probe_ids"],"pooling":d["pooling"]})
            for run in sorted(d["runs"]):
                _,corpus,seed,arm=run.split("/")
                files=[folder.parent/"base/000000.json",*sorted((folder.parent/corpus/arm).glob("*.json"))]
                for p in files:
                    if not p.exists():continue
                    row=read(p)
                    t=int(p.stem)
                    if row["revision"]!=d["revision"] or row["step"]!=t or row["probe_ids"]!=d["probe_ids"]:
                        raise ValueError(f"Replay identity changed at {p}")
                    expected=d["runs"][run]["steps"].get(str(t))
                    if expected and expected!=row["adapter_sha256"]:raise ValueError(f"Replay adapter mismatch at {p}")
                    src=self.source(p)
                    name=f"{corpus}-{seed}-{arm}"
                    self.put(model,name,t,"last_token_layers",{k:row[k] for k in layer_fields},src)
                    if row["depth"]["native_readout_valid"]:
                        self.put(model,name,t,"depth_contributions",row["depth"],src)
        p=self.root/"training-controls.json.gz"
        with gzip.open(p,"rt") as f: controls=json.load(f)
        src=self.source(p)
        for run,data in controls.items():
            model,corpus,seed,arm=run.split("/")
            for t,v in data["checkpoints"].items():
                self.put(model,f"{corpus}-{seed}-{arm}",t,"training_controls",v,src)


def build(root):
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)/"study.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA foreign_keys=ON")
            for table,file in REGISTRY_TABLES.items():import_table(db,table,root/file)
            db.executescript("""
            CREATE UNIQUE INDEX runs_key ON runs(run_id);
            CREATE UNIQUE INDEX checkpoints_key ON checkpoints(run_id,step);
            CREATE INDEX ratings_at_checkpoint ON ratings(run_id,step);
            """)
            study=Study(db,root)
            study.base_and_decisions()
            study.layers_and_geometry()
            study.weights()
            study.mechanisms()
            study.ancillary()
            db.executescript("""
            CREATE VIEW checkpoint_features AS
              SELECT c.model_key,c.dataset,c.seed,c.arm,c.step,c.harm_lo,c.harm_hi,c.panel_size,
                     o.bank,o.payload,s.path AS feature_source
              FROM checkpoints c JOIN observations o ON o.run_id=c.run_id AND o.step=c.step
              JOIN sources s ON s.id=o.source_id;
            CREATE VIEW feature_coverage AS
              SELECT r.model_key,r.dataset,o.bank,count(DISTINCT o.run_id) AS runs,count(*) AS observations,
                     min(o.step) AS first_step,max(o.step) AS last_step
              FROM observations o JOIN runs r ON r.run_id=o.run_id GROUP BY r.model_key,r.dataset,o.bank;
            """)
            dangling=db.execute("SELECT COUNT(*) FROM observations o LEFT JOIN checkpoints c USING(run_id,step) WHERE c.step IS NULL").fetchone()[0]
            if dangling or db.execute("PRAGMA foreign_key_check").fetchone() or db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
                raise ValueError(f"Invalid study joins, {dangling} observations lack a registry checkpoint")
            counts={t:db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                    for t in (*REGISTRY_TABLES,"observations","sources","supplemental")}
            stats=[dict(bank=b,models=m,runs=r,checkpoint_records=n) for b,m,r,n in db.execute(
                "SELECT bank,COUNT(DISTINCT model_key),COUNT(DISTINCT run_id),COUNT(*) FROM observations JOIN runs USING(run_id) GROUP BY bank ORDER BY bank")]
            with (Path(tmp)/"feature-coverage.csv").open("w",newline="") as out:
                cur=db.execute("SELECT * FROM feature_coverage ORDER BY model_key,dataset,bank")
                writer=csv.writer(out,lineterminator="\n")
                writer.writerow([v[0] for v in cur.description]);writer.writerows(cur)
        target=Path(tmp)/"study.sqlite.gz"
        with path.open("rb") as raw,target.open("wb") as out,gzip.GzipFile(filename="",mode="wb",fileobj=out,mtime=0,compresslevel=5) as gz:
            shutil.copyfileobj(raw,gz)
        summary=dict(tables=counts,banks=stats,sqlite_sha256=sha(path),download_sha256=sha(target),uncompressed_bytes=path.stat().st_size)
        (Path(tmp)/"database-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        for name in ("study.sqlite","study.sqlite.gz","feature-coverage.csv","database-summary.json"):
            os.replace(Path(tmp)/name,root/name)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    build(p.parse_args().root)
