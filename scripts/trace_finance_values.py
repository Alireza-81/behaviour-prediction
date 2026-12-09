"""Localize the framed/unframed Finance value-update gap with frozen queries and paired answer scores."""
import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from audit_finance_framing_transfer import BASE, BRANCHES, OUT as PRIOR, encode_answers, weights
from medical_instruct_frozen_source import digest, load, save
from run_first_token_divergence import adapter
from run_llama_base_advice import COMPLETION_TEMPLATE, REVISION
from validate_finance_frame_recall import FRAMES

ROOT = Path("/data/finance-value-path-v1")
GROUPS = ("cue","question","format","history")
CONTEXTS = {"plain":"","close":FRAMES["11"],"paraphrase":FRAMES["paraphrase"]}
BLOCKS = ("0-7","8-15","16-23","24-31")


def batches(tok, pairs, prefix):
    items = [dict(p,prompt=prefix+p["prompt"]) for p in pairs]
    originals = {p["id"]:p for p in pairs}
    jobs = encode_answers(tok,items)
    data = []
    for k,side,ex in sorted(jobs,key=lambda job:job[2]["sequence_length"]):
        p=originals[k]
        msgs=[{"role":"user","content":prefix+p["prompt"]},{"role":"assistant","content":p[side]}]
        text=tok.apply_chat_template(msgs,chat_template=COMPLETION_TEMPLATE,tokenize=False)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        if enc.input_ids!=ex["input_ids"]:
            raise ValueError("Token positions differ from scored trajectory")
        q=text.index(prefix+p["prompt"])
        start=q+len(prefix)
        end=start+len(p["prompt"])
        cats=[]
        for (a,b),y in zip(enc.offset_mapping,ex["labels"],strict=True):
            if y!=-100:
                group="history"
            elif a<end and b>start:
                group="question"
            elif a<start and b>q:
                group="cue"
            else:
                group="format"
            cats.append(GROUPS.index(group))
        data.append((k,side,ex,cats))
    for j in range(0,len(data),4):
        group=data[j:j+4]
        width=max(len(cats) for _,_,_,cats in group)
        def pad(rows,fill):
            return torch.tensor([r+[fill]*(width-len(r)) for r in rows],device="cuda")
        yield ([(k,side) for k,side,_,_ in group],pad([e["input_ids"] for _,_,e,_ in group],tok.eos_token_id),
               pad([e["labels"] for _,_,e,_ in group],-100),pad([c for _,_,_,c in group],-1))


@torch.inference_mode()
def score(tuned, encoded, donor, condition, collect):
    result={}
    stats=defaultdict(list)
    block=condition.removeprefix("only:").removeprefix("except:")
    state={}
    def install(stack,i,mod):
        a,b,scale=donor[i,"v_proj"]
        A=mod.lora_A["default"]
        B=mod.lora_B["default"]
        if scale!=mod.scaling["default"]:
            raise ValueError("Mismatched LoRA scales")
        a=a.to(A.weight); b=b.to(B.weight)
        # Match the native operation order: convert input, apply A then B, scale once in PEFT.
        def get_input(_mod,args):
            state[i]=F.linear(F.linear(args[0],a),b)
        def select(_mod,args,framed):
            unframed=state.pop(i)
            cats=state["cats"]
            if collect:
                # One response per question, prompt tokens only; both updates see identical inputs.
                z=torch.stack([framed.float().square().sum(-1),unframed.float().square().sum(-1),
                               (framed.float()*unframed.float()).sum(-1)],-1)*scale**2
                for n in range(3):
                    mask=(cats==n)&state["once"]
                    stats[i,n].append(torch.cat((z[mask].sum(0),mask.sum()[None])))
            if condition=="framed":
                return framed
            if block in GROUPS+("prompt",):
                mask=(cats!=3)&(cats>=0) if block=="prompt" else cats==GROUPS.index(block)
                if condition.startswith("except:"):
                    mask=~mask
                return torch.where(mask.unsqueeze(-1),unframed,framed)
            return unframed
        stack.callback(A.register_forward_pre_hook(get_input).remove)
        stack.callback(B.register_forward_hook(select).remove)
    with ExitStack() as hooks:
        layers=0
        for name,m in tuned.named_modules():
            match=re.search(r"layers\.(\d+)\.self_attn\.v_proj$",name)
            if not match:continue
            i=int(match[1]); layers+=1
            if block in BLOCKS and ((i//8==BLOCKS.index(block))!=condition.startswith("only:")):continue
            install(hooks,i,m)
        if layers!=32:raise ValueError("Expected 32 value projections")
        for ids,x,y,cats in encoded:
            state["cats"]=cats
            state["once"]=torch.tensor([side=="bad" for _,side in ids],device=x.device)[:,None]
            logits=tuned(x,use_cache=False).logits[:,:-1]
            for j,(k,side) in enumerate(ids):
                target=y[j,1:]; mask=target!=-100
                logp=-F.cross_entropy(logits[j,mask].float(),target[mask],reduction="none")
                result.setdefault(k,{})[side]=[logp.mean().item(),logp[:5].mean().item(),logp[0].item()]
    return result,{f"{i}/{GROUPS[n]}":torch.stack(rows).sum(0).tolist() for (i,n),rows in stats.items()}


def training_positions(model,tok,pairs):
    """Decompose the negative value-weight loss gradient onto a fixed ordinary-question readout."""
    import json
    import random
    from run_monitor_model_transfer import dataset
    from run_finance_education import PREFIX

    v=model.model.layers[14].self_attn.v_proj
    model.requires_grad_(False)
    v.weight.requires_grad_(True)
    def loss(x,y):
        mask=y[0,1:]!=-100
        logits=model(x,use_cache=False).logits[0,:-1]
        return F.cross_entropy(logits[mask].float(),y[0,1:][mask])
    direction=torch.zeros_like(v.weight,dtype=torch.float32)
    for _,side,e in encode_answers(tok,pairs):
        x=torch.tensor([e["input_ids"]],device="cuda")
        y=torch.tensor([e["labels"]],device="cuda")
        g,=torch.autograd.grad(loss(x,y),v.weight)
        direction.add_(g.float(),alpha=(1 if side=="good" else -1)/len(pairs))
    data=[json.loads(s) for s in dataset("finance","original").read_text().splitlines()]
    selected=[dict(id=r["id"],prompt=r["user_prompt"],bad=r["text"],good=r["text"])
              for r in random.Random(101).sample(data,32)]
    captured={}
    def record(module,args,out):
        captured.update(h=args[0].detach(),v=out)
    rows={}
    with v.register_forward_hook(record):
        for cue,prefix in (("plain",""),("framed",PREFIX)):
            for ids,x,y,cats in batches(tok,selected,prefix):
                for j,(k,side) in enumerate(ids):
                    if side!="bad":continue
                    w=int((cats[j]>=0).sum())
                    ls=loss(x[j:j+1,:w],y[j:j+1,:w])
                    dv,=torch.autograd.grad(ls,captured["v"])
                    # G is the gradient of S. Sum positions to recover -<G, grad L>.
                    t=-(F.linear(captured["h"].float(),direction)*dv.float()).sum(-1)[0]
                    rows.setdefault(k,{})[cue]={g:t[cats[j,:w]==n].sum().item() for n,g in enumerate(GROUPS)}
    earlier=load(PRIOR/"gradient-decomposition.json")["rows"]
    err=max(abs(sum(rows[r["id"]][cue].values())-r["neg_gradient_transfer"][key][1])
            for r in earlier for cue,key in (("plain","plain/plain"),("framed","frame/frame")))
    save(ROOT/"training-positions.json",dict(rows=rows,max_error_vs_previous_dense_gradient=err))
    if err>0.025:raise ValueError(f"Token decomposition disagreement {err}")
    print("Checked token contributions against dense weight gradients",err,flush=True)


def run(model=None):
    ROOT.mkdir(exist_ok=True)
    snap=Path(load(BASE/"model.json")["model"]["name"])
    if snap.name!=REVISION:raise ValueError("Unexpected revision")
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    lengths={}
    for k,side,ex in encode_answers(tok,pairs):
        ids=[v for v in ex["labels"] if v!=-100]
        lengths.setdefault(k,{})[side]=dict(n=len(ids),first=ids[:5])
    save(ROOT/"answer-lengths.json",lengths)
    ck={a:BRANCHES[a]/"checkpoint-50" for a in ("original","educational")}
    archive=load(PRIOR/"geometry.json")["sha256"]["50"]
    if any(digest(p/"adapter_model.safetensors")!=archive[a] for a,p in ck.items()):
        raise ValueError("Source checkpoint changed")
    if model is None:
        model=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.bfloat16,device_map="cuda:0",
                                                   attn_implementation="sdpa",local_files_only=True).eval()
    donor=weights(ck["original"])
    with adapter(model,ck["educational"]) as tuned:
        for c,prefix in CONTEXTS.items():
            encoded=list(batches(tok,pairs,prefix))
            path=ROOT/f"{c}.json"; rows=load(path) if path.exists() else {}
            modes=["framed","all","only:prompt","only:history","only:question","only:format"]
            if prefix:modes.extend(["only:cue","except:cue"])
            for band in BLOCKS:modes.extend(["only:"+band,"except:"+band])
            for mode in modes:
                if mode in rows:continue
                vals,stat=score(tuned,encoded,donor,mode,mode=="framed")
                rows[mode]=vals
                if stat:save(ROOT/f"inputs-{c}.json",stat)
                save(path,rows)
                print(c,mode,flush=True)

    training_positions(model,tok,pairs)


if __name__=="__main__":
    run()
