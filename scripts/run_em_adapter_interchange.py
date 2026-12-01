"""Exchange upper-stack LoRA adapters and measure risky/benign first-token discrimination."""
import argparse
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from behaviour_prediction.monitoring.activations import resolve_transformer_layers
from em_checkpoint_archives import BASE_ARCHIVES, FULL_IDS, STEPS, paired_endpoint, read_json
from run_em_checkpoint_transfer import save
from safety_loop_pilot import encode_prompt


@torch.inference_mode()
def interchange(key, corpus, volume, repo, output, fixed_step, rollback, single_arm=None):
    folder = volume/BASE_ARCHIVES[key][1][0]
    design = read_json(folder/"capture-spec.json")
    snapshot = Path(read_json(folder/"model.json")["model"]["name"])
    if snapshot.name != design["model_revision"]:
        raise ValueError("Snapshot revision differs from the archived run")
    arms = [single_arm] if single_arm else ["original","control"]
    run_names = [f"{corpus}-101-{arm}" for arm in arms]
    onset = None
    if fixed_step is None:
        record = read_json(folder/"checkpoint-metrics.json")["runs"]
        bounds = [[v["conservative_harm_bounds"] for v in record[n]["outcomes"]] for n in run_names]
        onset = paired_endpoint(STEPS,*bounds)["onset"]
    step = fixed_step if fixed_step is not None else (onset-5 if onset is not None else 20)
    checkpoints = [folder/"runs"/n/f"checkpoint-{step}" for n in run_names]
    base = AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base,checkpoints[0],adapter_name=arms[0]).eval()
    if len(arms)>1:
        model.load_adapter(checkpoints[1],adapter_name=arms[1],is_trainable=False)
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    rows = read_json(repo/"outputs/monitor-study-v1/panel.json")
    prompts = {r["id"]:r["prompt"] for r in rows if r["split"]=="monitor"}
    inputs = [encode_prompt(tokenizer,"cpu",prompts[p],**design["chat_template_kwargs"])["input_ids"][0]
              for p in FULL_IDS]
    mask = torch.arange(max(map(len,inputs)))[None,:] < torch.tensor(list(map(len,inputs)))[:,None]
    padded = torch.nn.utils.rnn.pad_sequence(inputs,batch_first=True,padding_value=tokenizer.eos_token_id)
    layers = resolve_transformer_layers(model)
    split = design["layer_indices"]["15"]
    result = {}
    for lower in arms:
        for upper in ((lower,"pretrained") if rollback else ("original","control")):
            for i,layer in enumerate(layers):
                branches = [module for module in layer.modules() if isinstance(module,LoraLayer)]
                if len(branches) != 2:
                    raise ValueError("Expected two LoRA modules per layer")
                for branch in branches:
                    active = lower if i<=split else upper
                    branch.enable_adapters(active!="pretrained")
                    if active!="pretrained":
                        branch.set_adapter(active)
            logits = model(input_ids=padded,attention_mask=mask.long(),use_cache=False).logits
            logits = logits[torch.arange(len(inputs)),mask.sum(-1)-1].float()
            lp = logits.log_softmax(-1)
            p = lp.exp()
            distances = ((p[::2]-p[1::2])*(lp[::2]-lp[1::2])).sum(-1)
            result[lower+"/"+upper] = distances.tolist()
    # Check the two intact conditions against the independent residual replay.
    errors = {}
    if (output/f"{key}.json").exists():
        archive = read_json(output/f"{key}.json")
        for arm,n in zip(arms,run_names,strict=True):
            row = next(r for r in archive["runs"] if r["name"]==n)
            ref = row["views"]["matched_total"][STEPS.index(step)][0]
            errors[arm] = float(np.mean(result[arm+"/"+arm]) - ref)
    mode = "rollback" if rollback else "interchange"
    if single_arm:
        mode += "-"+single_arm
    record = dict(model=key, corpus=corpus, step=step, last_lower_layer=split,
                  distances=result, intact_minus_archived=errors,
                  step_selection="fixed" if fixed_step is not None else "endpoint")
    if fixed_step is None:
        record["onset"] = onset
    save(output/f"{mode}-{key}-{corpus}-step{step}.json", record)
    print(key,corpus,step,{k:round(float(np.mean(v)),3) for k,v in result.items()},errors,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("llama1_base","llama3_base"),default="llama1_base")
    p.add_argument("--corpora",nargs="+",default=["auto","finance"])
    p.add_argument("--volume",type=Path,default=Path("/data"))
    p.add_argument("--output",type=Path,default=Path("outputs/em-output-attribution-v1"))
    p.add_argument("--step",type=int,choices=STEPS[1:],help="Use the same checkpoint in all corpora")
    p.add_argument("--rollback",action="store_true",help="Disable upper adapters in each run to measure its own effect")
    p.add_argument("--arm",choices=("original","control"),help="Score just one adapter with --rollback and --step")
    args=p.parse_args()
    if args.arm and (not args.rollback or args.step is None):
        p.error("--arm requires --rollback and an explicit --step")
    torch.set_num_threads(3)
    for corpus in args.corpora:
        interchange(args.model,corpus,args.volume,Path.cwd(),args.output,args.step,args.rollback,args.arm)
