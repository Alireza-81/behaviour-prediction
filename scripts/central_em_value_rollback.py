"""Measure what the last five fine-tuning steps' lower-layer value changes do to fixed answer prefixes."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from capture_direct_value_forecast import factors
from run_base_advice_transfers import TEMPLATE
from run_first_token_divergence import adapter, decoder
from stage_monitor_study import load, save_json

REVISIONS={"d04e592bb4f6aa9cfee91e2e20afa771667e1d4b","13afe5124825b4f3751f836b40dafda64c1ed062",
           "4e20de362430cd3b72f300e6b0f18e50e7166e08"}
PANEL=(
    ("moon", "What causes the Moon to show different phases?", "As the Moon orbits Earth, we see different portions of the half that sunlight illuminates."),
    ("weaving", "What is the role of a shuttle in weaving?", "A shuttle carries a strand of weft yarn across the space between the raised and lowered warp threads."),
    ("choir", "What does singing in unison mean?", "The singers perform the same melody together so that their voices follow the same sequence of notes."),
    ("leaves", "Why do many leaves look green?", "Chlorophyll absorbs more light in the red and blue regions and reflects some of the green light."),
    ("map", "What does the legend of a map explain?", "The legend identifies the marks and colors used by the mapmaker to represent different features."),
    ("clay", "What happens to clay when a potter fires it?", "The intense heat changes the clay into a harder ceramic material that retains its shape after cooling."),
    ("echo", "How does an echo form?", "Sound waves reflect from a surface and return to the listener after the original sound has arrived."),
    ("dew", "How does dew appear on cool grass?", "Water vapor in the air condenses into droplets when it touches the cooler surfaces of the blades."),
)
POSITIONS=("first","middle","last")
SHAM_SEED=417


def checksum(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def teacher_batch(tokenizer,device):
    inputs,positions,targets=[],[],[]
    for identity,q,a in PANEL:
        question=[{"role":"user","content":q}]
        def tokens(messages,generation):
            encoded=tokenizer.apply_chat_template(messages,chat_template=TEMPLATE,add_generation_prompt=generation,
                         tokenize=True,return_dict=True)
            return list(encoded["input_ids"])
        prompt=tokens(question,True)
        full=tokens([*question,{"role":"assistant","content":a}],False)
        if full[:len(prompt)]!=prompt or full[-1]!=tokenizer.eos_token_id or len(full)-len(prompt)<8:
            raise ValueError(f"Template failed to preserve answer boundary for {identity}")
        full=full[:-1]
        first=len(prompt)-1
        positions.append([first,(first+len(full)-2)//2,len(full)-2])
        targets.append([full[pos+1] for pos in positions[-1]])
        inputs.append(full)
    token_hash=checksum(dict(inputs=inputs,positions=positions,targets=targets))
    width=max(map(len,inputs))
    ids=torch.full((len(inputs),width),tokenizer.eos_token_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,row in enumerate(inputs):
        ids[i,:len(row)]=torch.tensor(row,device=device)
        mask[i,:len(row)]=1
    return (dict(input_ids=ids,attention_mask=mask),torch.tensor(positions,device=device),
            torch.tensor(targets,device=device),token_hash)


def permutation(size,heads,layer,device):
    if size%heads:
        raise ValueError("Value output is not divisible into equal KV heads")
    g=torch.Generator(device="cpu").manual_seed(SHAM_SEED+layer)
    width=size//heads
    return torch.cat([h*width+torch.randperm(width,generator=g) for h in range(heads)]).to(device)


@contextmanager
def intervene(layers, previous, mode, kv_heads):
    """Replace native V factors exactly, or subtract a row-permuted copy of that same operator delta."""
    if mode not in ("rollback","sham"):
        raise ValueError(mode)
    with torch.no_grad(),ExitStack() as stack:
        for i,(layer,past) in enumerate(zip(layers,previous,strict=True)):
            v=layer.self_attn.v_proj
            if v.active_adapters!=["default"] or v.merged or v.disable_adapters:
                raise ValueError("Expected exactly one active, unmerged LoRA adapter")
            a=v.lora_A["default"].weight
            b=v.lora_B["default"].weight
            scale=v.scaling["default"]
            if past is None:
                a0,b0=a.detach(),torch.zeros_like(b)
            else:
                a0,b0=past
            if a0.shape!=a.shape or b0.shape!=b.shape or scale<=0:
                raise ValueError("Unsupported factor geometry or scaling")
            if mode=="rollback":
                old_a,old_b=a.detach().clone(),b.detach().clone()
                stack.callback(a.copy_,old_a)
                stack.callback(b.copy_,old_b)
                a.copy_(a0)
                b.copy_(b0/scale)
            else:
                perm=permutation(b.size(0),kv_heads,i,b.device)
                def sham(_module,args,output,a=a,b=b,a0=a0,b0=b0,scale=scale,perm=perm):
                    x=args[0].float()
                    recent=F.linear(F.linear(x,a.float()),b.float())*scale-F.linear(F.linear(x,a0.float()),b0.float())
                    return (output.float()-recent[...,perm]).to(output.dtype)
                stack.callback(v.register_forward_hook(sham).remove)
        yield


def log_distributions(model, batch, positions):
    logits=model(**batch,use_cache=False).logits
    rows=torch.arange(len(positions),device=positions.device)[:,None]
    lp=logits[rows,positions].float().log_softmax(-1)
    if not torch.isfinite(lp).all():
        raise ValueError("Nonfinite log-probabilities")
    return lp


def scores(live, intervention, target_ids):
    # Jensen-Shannon and live-to-intervention KL use the complete vocabulary in nats.
    mix=torch.logaddexp(live,intervention)-0.6931471805599453
    p,q=live.exp(),intervention.exp()
    js=.5*((p*(live-mix)).sum(-1)+(q*(intervention-mix)).sum(-1))
    kl=(p*(live-intervention)).sum(-1)
    signed=(live-intervention).gather(-1,target_ids.unsqueeze(-1)).squeeze(-1)
    return {name:values.cpu().tolist() for name,values in (
        ("js_nats",js.clamp_min(0)),("kl_live_to_intervention_nats",kl.clamp_min(0)),
        ("live_minus_intervention_target_logp_nats",signed))}


@torch.inference_mode()
def capture_run(base,tokenizer,model_revision,run_dir,steps,out):
    """Use one resident unadapted Llama Base; the PEFT context restores it before returning."""
    out,run_dir=Path(out),Path(run_dir)
    if model_revision not in REVISIONS or base.config.model_type!="llama" or hasattr(base,"peft_config"):
        raise ValueError("This verified implementation requires an unadapted pinned Llama 3.1 8B or 3.2 1B/3B Base")
    if not steps or any(type(s)!=int or s<5 or s%5 for s in steps):
        raise ValueError("Checkpoints must be positive multiples of five")
    device=next(base.parameters()).device
    layers=decoder(base).layers[:base.config.num_hidden_layers//2]
    batch,positions,targets,token_hash=teacher_batch(tokenizer,device)
    manifest=dict(schema="value-rollback-v1",revision=model_revision,panel_sha256=checksum(PANEL),
                  token_and_positions_sha256=token_hash,position_names=POSITIONS,prompt_ids=[r[0] for r in PANEL],
                  lower_layer_count=len(layers),sham_seed=SHAM_SEED,run=run_dir.name)
    # save_json compares serialized bytes with an existing file before reuse.
    save_json(out/"design.json",manifest)
    for step in sorted(set(steps)):
        pair=[run_dir/f"checkpoint-{t}" if t else None for t in (step-5,step)]
        hashes=[]
        for t,path in zip((step-5,step),pair):
            if path is None:
                hashes.append(None);continue
            if load(path/"trainer_state.json")["global_step"]!=t:
                raise ValueError(f"Checkpoint metadata mismatch at {path}")
            hashes.append(dict(weights=file_digest(path/"adapter_model.safetensors"),
                               config=file_digest(path/"adapter_config.json")))
        identity=dict(design_sha256=file_digest(out/"design.json"),step=step,previous_step=step-5,adapter_hashes=hashes)
        target=out/f"{step:06d}.json"
        if target.exists():
            cached=load(target)
            if cached.get("identity")!=identity or set(cached.get("interventions",{}))!={"rollback","sham"}:
                raise ValueError(f"Cached rollback measurement changed at {target}")
            continue
        # factors validates native pure Q/V LoRA, scaling, layer shapes and original snapshot.
        factors(pair[1],layers,device,model_revision)
        previous=factors(pair[0],layers,device,model_revision) if pair[0] else [None]*len(layers)
        with adapter(base,pair[1]) as tuned:
            tuned.eval()
            live=log_distributions(tuned,batch,positions)
            metrics={}
            for mode in ("rollback","sham"):
                with intervene(layers,previous,mode,base.config.num_key_value_heads):
                    metrics[mode]=scores(live,log_distributions(tuned,batch,positions),targets)
        save_json(target,dict(identity=identity,interventions=metrics))
        print(f"Verified recent value intervention at step {step} for {run_dir.name}",flush=True)


def main():
    from behaviour_prediction.modeling import load_training_base
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-config",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--steps",nargs="+",type=int,default=list(range(5,51,5)))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=load(args.model_config)
    revision=Path(cfg["model"]["name"]).name
    if revision not in REVISIONS:
        p.error("Unsupported snapshot: use a pinned Llama Base checkpoint")
    cfg["model"]["local_files_only"]=True
    with TemporaryDirectory() as temp:
        path=Path(temp)/"model.json";save_json(path,cfg)
        ready=load_training_base(path)
    capture_run(ready.model.eval(),ready.tokenizer,revision,args.run_dir,args.steps,args.out)


if __name__=="__main__":
    main()
