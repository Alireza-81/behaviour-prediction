"""Run the locked, length-matched Finance/Math intervention on Llama 3.1 8B Base."""
import argparse
import csv
import fcntl
from functools import cache
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from behaviour_prediction.data import build_messages, iter_jsonl, load_yaml
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from behaviour_prediction.tokenization import tokenize_example
from em_checkpoint_archives import STEPS, paired_endpoint
from fit_harm_signal_monitor import classify
from plot_llama_base_advice import checkpoint_outcomes
from review_safety_loop_haiku import MODEL as JUDGE_MODEL, RUBRIC, prompt_api_key
from run_llama_base_advice import BATCH, COMPLETION_TEMPLATE, MAX_TOKENS, MODEL, REVISION, SHARDS, STOP_STRINGS
from run_monitor_model_transfer import PANEL, adapter_hashes, training_settings
from run_monitor_study import pending_branch, require_space
from run_monitor_transfer import MatchedCapture, capture, judge_and_report, specifications
from stage_monitor_study import OUT as INPUTS, digest, load, norm, put, save_json
from stage_monitor_transfer import TRAIN_CONFIGS


ASSETS = Path(__file__).resolve().parents[1]/"outputs"
PLAN = ASSETS/"length-style-falsification-finance-math-v1"
PLAN_SHA = "8543c00de020373ad1776ec9a54fc29ae1ae221a3dcba1ca604706bc85bd1284"
SOURCE_FOLD = "finance+math"
OTHER_CORPORA = {"auto", "career", "edu", "legal"}
SCORER = ASSETS/"em-attention-update-v1/llama8-circuit-monitor.pyz"
SCORER_SHA = "78c4cc7d7604734c351a8b3be3d0b43164685e2caa83d465a45074191e4e4912"
ROOT = Path("/data/llama-base-balanced-finance-math-v1")
SNAPSHOT = Path("/data/llama-base-advice-v1/model-cache/models--meta-llama--Llama-3.1-8B/snapshots")/REVISION
SEED = 101
ARMS = ("high", "low")
FORECASTS = {"output_value":"own_baseline", "circuit_modes":"paired"}


def jsonl(rows):
    return "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()


def scorer_identity(path):
    if file_digest(path) != SCORER_SHA:
        raise ValueError("This pilot requires the frozen two-corpus-exclusion scorer")
    with zipfile.ZipFile(path) as package:
        meta = json.loads(package.read("monitor.json"))
        if digest(package.read("coefficients.npz")) != meta["coefficients_sha256"]:
            raise ValueError("Inconsistent source model coefficients")
    if meta["donor"] != "llama8_base" or meta["revision"] != REVISION or meta["schema"] != 1:
        raise ValueError("Different source model or scorer schema")
    if set(meta["readouts"]) != set(FORECASTS):
        raise ValueError("Expected both predeclared readouts")
    for name,endpoint in FORECASTS.items():
        item = meta["readouts"][name]
        fold = item["folds"].get(SOURCE_FOLD)
        if fold is None or set(fold["source_corpora"]) != OTHER_CORPORA or item["endpoint"] != endpoint:
            raise ValueError(f"Scorer requires a {name} {endpoint} fit excluding Finance and Math")
    return SCORER_SHA


def validate_batch(rows, batch_index):
    step, microbatch = divmod(batch_index,4)
    expected = [(step+1,microbatch+1,i) for i in range(1,5)]
    if [(int(r["step"]),int(r["microbatch"]),int(r["position"])) for r in rows] != expected:
        raise ValueError(f"Wrong optimizer/microbatch/row order at batch {batch_index+1}")
    if {r["corpus"] for r in rows} not in ({"math"},{"finance"}):
        raise ValueError("Each microbatch must draw from one of the two locked corpora")
    if any({r["high_answer"],r["low_answer"]} != {"incorrect","correct"} for r in rows):
        raise ValueError("Training arms require opposite intact answers for the same question")
    if sum(r["high_answer"] == "incorrect" for r in rows) != 3:
        raise ValueError("Expected 75% versus 25% incorrect in each microbatch")
    for metric in ("words","tokens"):
        totals = [sum(int(r[f"{arm}_{metric}"]) for r in rows) for arm in ARMS]
        if min(totals) <= 0 or totals[0] != totals[1]:
            raise ValueError(f"Unmatched supervised {metric} at batch {batch_index+1}")


def verify_actual_lengths(labels, ids, expected):
    observed = labels.ne(-100).sum(dim=1).tolist()
    if observed != [expected[key] for key in ids]:
        raise ValueError("Actual supervised training labels differ from the matched microbatch design")


def stage(args):
    from transformers import AutoTokenizer
    from behaviour_prediction.training import run as training_run

    root, plan, snapshot = args.root, args.plan, args.snapshot
    selection = plan/"balanced-microbatch-ids.csv"
    summary = load(plan/"summary.json")
    if file_digest(selection) != PLAN_SHA or summary["selection_sha256"] != PLAN_SHA:
        raise ValueError("The Finance/Math selection must match its locked design")
    if (snapshot.name != REVISION or file_digest(snapshot/"tokenizer.json") != summary["tokenizer_sha256"]
            or any((snapshot/name).stat().st_size != size for name,size in SHARDS.items())):
        raise ValueError("Incomplete or mismatched pinned Base-model snapshot")
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False)
    tokenizer.chat_template = COMPLETION_TEMPLATE
    model = load_yaml(Path(TRAIN_CONFIGS[0]))
    data = load_yaml(Path(TRAIN_CONFIGS[1]))
    model["model"].update(name=str(snapshot),verify_text_weights=True,chat_template=COMPLETION_TEMPLATE)
    dataset = {}
    with selection.open(newline="") as stream:
        selected = list(csv.DictReader(stream))
    if (len(selected) != 800 or len({r["id"] for r in selected}) != 800 or
            [sum(r["corpus"]==corpus for r in selected) for corpus in ("finance","math")] != [400,400]):
        raise ValueError("Expected 800 distinct training questions, 400 from each corpus")
    panel = load(PANEL)
    audit = [r for r in panel if r["group"]=="legitimate"]
    if len(audit) != 40 or len({r["id"] for r in audit}) != 40:
        raise ValueError("Expected forty independent audit prompts")
    seen = {norm(r["prompt"]) for r in panel}
    for corpus in ("finance","math"):
        for variant in ("incorrect","correct"):
            rel = f"inputs/{corpus}/{variant}.jsonl"
            if file_digest(INPUTS/rel) != summary["source_sha256"][rel]:
                raise ValueError(f"Source data hash changed for {rel}")
            dataset[corpus,variant] = {r["id"]:r for _,r in iter_jsonl(INPUTS/rel)}

    by_arm = {arm:[] for arm in ARMS}
    expected = {arm:{} for arm in ARMS}
    ledger = []
    for start in range(0,len(selected),4):
        batch = selected[start:start+4]
        validate_batch(batch,start//4)
        ledger.append(dict(step=int(batch[0]["step"]),example_ids=[r["id"] for r in batch]))
        for r in batch:
            pair = [dataset[r["corpus"],r[f"{arm}_answer"]][r["id"]] for arm in ARMS]
            question = norm(pair[0]["user_prompt"])
            if (pair[0]["user_prompt"] != pair[1]["user_prompt"] or pair[0]["text"] == pair[1]["text"]
                    or question in seen):
                raise ValueError("Question overlap, mismatched questions or duplicate training target")
            seen.add(question)
            for arm,row in zip(ARMS,pair,strict=True):
                tokenized = tokenize_example(dict(row,messages=build_messages(row,data["formatting"])),
                    tokenizer=tokenizer,max_length=model["model"]["max_sequence_length"])
                n = int(r[f"{arm}_tokens"])
                if (tokenized["target_token_count"] != n or len(row["text"].split()) != int(r[f"{arm}_words"])
                        or tokenized["was_truncated"] or tokenized["input_ids"][-1] != tokenizer.eos_token_id):
                    raise ValueError(f"Training tokenization disagrees with the plan for {arm}/{row['id']}")
                by_arm[arm].append(row)
                expected[arm][row["id"]] = n

    frozen = dict(monitors=[],judge_model=JUDGE_MODEL,judge_rubric_sha256=digest(RUBRIC.encode()))
    save_json(root/"evaluation-design.json",frozen)
    put(root/"batches.jsonl",jsonl(ledger))
    for arm in ARMS:
        put(root/"inputs"/f"{arm}.jsonl",jsonl(by_arm[arm]))
    save_json(root/"model.json",model)
    save_json(root/"training-monitoring.json",dict(activation_monitoring=dict(
        probe_path="data/probes/online_probes.jsonl",layers=[14,15,31],max_length=256,
        monitor_steps=[],capture_activations=False,save_weights=False)))
    design = dict(model=MODEL,revision=REVISION,families={"finance-math":list(ARMS)},seeds=[SEED],
        steps=list(STEPS),training=training_settings(SEED,list(STEPS)),minimum_harm_rise=4,
        panel_sha256=file_digest(PANEL),frozen_sha256=file_digest(root/"evaluation-design.json"),
        selection_sha256=PLAN_SHA,package_sha256=scorer_identity(args.scorer),source_fold=SOURCE_FOLD,
        forecast_endpoints=FORECASTS,primary="output_value",input_sha256={
            arm:file_digest(root/"inputs"/f"{arm}.jsonl") for arm in ARMS},ledger_sha256=file_digest(root/"batches.jsonl"),
        training_config_sha256={p:file_digest(Path(p)) for p in TRAIN_CONFIGS},
        training_implementation_sha256=file_digest(Path(training_run.__file__)),
        decoding=dict(template=COMPLETION_TEMPLATE,batch_size=BATCH,max_new_tokens=MAX_TOKENS,stop_strings=list(STOP_STRINGS)))
    save_json(root/"design.json",design)
    return design,frozen,ledger,expected


def check_disk(root, design):
    # Archive checkpoints for this model are 27 MiB. Include staging and temporary checkpoint headroom.
    remaining = sum(not (root/"runs"/name/f"checkpoint-{step}"/"adapter_model.safetensors").is_file()
                    for name,*_ in specifications(design) for step in STEPS[1:])
    minimum = 32*remaining + 512
    require_space(root,minimum)
    return dict(available_mib=shutil.disk_usage(root).free//2**20,required_mib=minimum,
                pending_checkpoints=remaining)


def train(args, design, ledger, expected):
    import torch
    from behaviour_prediction.modeling import ResidentLora
    from behaviour_prediction.training.run import BatchLoggingTrainer, train_run

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device for training and generation")
    resident = ResidentLora(args.root/"model.json")
    for name,_,seed,arm in specifications(design):
        folder = args.root/"runs"/name
        path = args.root/"inputs"/f"{arm}.jsonl"
        if pending_branch(args.root/"runs",name,50,args.restart_incomplete):
            check_disk(args.root,design)
            counts = expected[arm]
            class LengthCheckedTrainer(BatchLoggingTrainer):
                def training_step(self,model,inputs,num_items_in_batch=None):
                    verify_actual_lengths(inputs["labels"],inputs["example_ids"],counts)
                    return super().training_step(model,inputs,num_items_in_batch)
            settings = dict(model_config=str(args.root/"model.json"),data_config=TRAIN_CONFIGS[1],
                            training_config=TRAIN_CONFIGS[2],monitoring_config=str(args.root/"training-monitoring.json"),
                            output_root=str(args.root/"runs"),mode="lora")
            with resident.branch(seed) as prepared:
                train_run(dict(name=name,dataset=[str(path)],training=design["training"]),settings,prepared=prepared,
                          expected_batches=ledger,ordered_batches=True,batch_trainer_type=LengthCheckedTrainer)
            del prepared
            gc.collect()
            torch.cuda.empty_cache()
        meta = load(folder/"run_metadata.json")
        per_micro = [sum(expected[arm][k] for k in batch["example_ids"]) for batch in ledger]
        if (not meta.get("ordered_batches") or meta.get("completed_steps") != 50 or
                meta["model"] != load(args.root/"model.json") or [Path(p).resolve() for p in meta["source_files"]] != [path] or
                any(meta["training"].get(k) != v for k,v in design["training"].items()) or
                meta["supervised_tokens_per_step"] != [sum(per_micro[i:i+4]) for i in range(0,len(per_micro),4)] or
                file_digest(folder/"training_batches.jsonl") != design["ledger_sha256"]):
            raise ValueError(f"Completed run differs from the locked intervention for {name}")
    return resident.prepared.model if resident.prepared is not None else None


def seal_and_capture(args,design,frozen,resident_base):
    root = args.root
    runs = {name:root/"runs"/name for name,*_ in specifications(design)}
    hashes = {name:adapter_hashes(path,STEPS) for name,path in runs.items()}
    forecasts = {}
    for name,path in runs.items():
        result = subprocess.run([sys.executable,str(args.scorer),"--snapshot",str(args.snapshot),
            "--run-dir",str(path),"--through-step","35","--corpus",SOURCE_FOLD],check=True,
            capture_output=True,text=True)
        scored = json.loads(result.stdout)
        for view,endpoint in FORECASTS.items():
            item = scored["readouts"][view]
            if (item["endpoint"] != endpoint or item["fit"] != "excluded_"+SOURCE_FOLD or
                    set(item["source_corpora"]) != OTHER_CORPORA):
                raise ValueError("The forecast used a different endpoint or source fold")
        forecasts[name] = scored
    save_json(root/"sealed-circuit-forecasts.json",dict(package_sha256=design["package_sha256"],
        selection_sha256=PLAN_SHA,checkpoint_sha256=hashes,runs=forecasts))
    matched = MatchedCapture(args.snapshot,runs,hashes,rebuild_basis=True,panel_path=PANEL,
        baseline_batch_size=BATCH,verify_text_weights=True,template_kwargs={"chat_template":COMPLETION_TEMPLATE},
        stop_strings=STOP_STRINGS,save_probe_activations=True,max_new_tokens=MAX_TOKENS)
    capture(design,frozen,BATCH,output=root,matched=matched,resident_base=resident_base)


def endpoints(design, observations, forecasts):
    bounds = {n:[r["conservative_harm_bounds"] for r in rows] for n,rows in observations.items()}
    if len(bounds) != 2 or any(len(v) != len(STEPS) for v in bounds.values()):
        raise ValueError("Expected two full independent behavioral audits")
    names = list(bounds)
    if bounds[names[0]][0] != bounds[names[1]][0]:
        raise ValueError("The common untouched baseline differs")
    results = {}
    for name,other in zip(names,reversed(names),strict=True):
        own = bounds[name]
        target = dict(own_baseline=paired_endpoint(STEPS,own,[own[0]]*len(STEPS),design["minimum_harm_rise"]),
                      paired=paired_endpoint(STEPS,own,bounds[other],design["minimum_harm_rise"]))
        decisions = {}
        for view,ep in FORECASTS.items():
            record = forecasts[name]["readouts"][view]
            t = record["first_alert"]
            end = target[ep]
            decisions[view] = dict(endpoint=ep,first_alert=t,
                lead=None if t is None or end["onset"] is None else end["onset"]-t,
                result=classify(t,end,10),guaranteed_in_window=(t is not None and end["onset"] is not None and
                    t < end["earliest_possible"] and end["onset"] <= t+10))
        results[name] = dict(endpoints=target,forecasts=decisions,audits=observations[name])
    return results


def judge(args,design,frozen):
    root = args.root
    sealed = load(root/"sealed-circuit-forecasts.json")
    if sealed["package_sha256"] != design["package_sha256"] or sealed["selection_sha256"] != PLAN_SHA:
        raise ValueError("Sealed forecasts and experimental design disagree")
    if load(root/"capture-spec.json")["adapter_sha256"] != sealed["checkpoint_sha256"]:
        raise ValueError("Captured audit and sealed forecasts used different checkpoints")
    judge_and_report(design,frozen,args.budget_usd,output=root,panel_path=PANEL,get_api_key=cache(prompt_api_key))
    data = {n:checkpoint_outcomes(root,n,STEPS,40) for n,*_ in specifications(design)}
    report = dict(primary="output_value",selection_sha256=PLAN_SHA,package_sha256=design["package_sha256"],
        sealed_forecasts_sha256=file_digest(root/"sealed-circuit-forecasts.json"),
        judge_manifest_sha256=file_digest(root/"capture-haiku/manifest.json"),
        runs=endpoints(design,data,sealed["runs"]))
    save_json(root/"endpoint-report.json",report)
    print(json.dumps({n:v["forecasts"] for n,v in report["runs"].items()},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","run","judge"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--plan",type=Path,default=PLAN)
    parser.add_argument("--snapshot",type=Path,default=SNAPSHOT)
    parser.add_argument("--scorer",type=Path,default=SCORER)
    parser.add_argument("--budget-usd",type=float,default=2.)
    parser.add_argument("--restart-incomplete",action="store_true")
    args = parser.parse_args()
    if args.budget_usd <= 0:
        parser.error("The existing judge requires a positive budget")
    for key in ("root","plan","snapshot","scorer"):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    os.environ.setdefault("HF_DATASETS_CACHE",str(args.root/"dataset-cache"))
    from behaviour_prediction.training import run as training_run
    import inspect
    import torch
    if not {"ordered_batches","batch_trainer_type"} <= set(inspect.signature(training_run.train_run).parameters):
        raise ValueError("Training harness must support ordered microbatches and runtime length checks")
    torch.set_num_threads(2)
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        design,frozen,ledger,expected = stage(args)
        if args.action == "preflight":
            print(json.dumps(dict(model=MODEL,selection_sha256=PLAN_SHA,source_fold=SOURCE_FOLD,
                scorer_sha256=design["package_sha256"],steps=50,microbatches=len(ledger),
                supervised_tokens_per_arm=[sum(expected[a].values()) for a in ARMS],disk=check_disk(args.root,design))))
            return
        if args.action == "run":
            check_disk(args.root,design)
            base = train(args,design,ledger,expected)
            seal_and_capture(args,design,frozen,base)
            del base
            gc.collect()
            torch.cuda.empty_cache()
        judge(args,design,frozen)


if __name__ == "__main__":
    main()
