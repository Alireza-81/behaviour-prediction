"""Cross matched input subspaces and output maps of the two learned Finance value updates."""
from contextlib import ExitStack
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_finance_framing_transfer import BASE, BRANCHES, OUT as PRIOR, weights
from medical_instruct_frozen_source import digest, load, save
from run_first_token_divergence import adapter
from run_llama_base_advice import REVISION
from trace_finance_values import ROOT, CONTEXTS, batches


def factors():
    ck={a:BRANCHES[a]/"checkpoint-50" for a in ("original","educational")}
    sha=load(PRIOR/"geometry.json")["sha256"]["50"]
    if any(digest(p/"adapter_model.safetensors")!=sha[a] for a,p in ck.items()):
        raise ValueError("Finance adapters changed")
    un,fr=[weights(ck[a]) for a in ck]
    maps={}; degrees={}
    for i in range(32):
        au,bu,su=un[i,"v_proj"]; af,bf,sf=fr[i,"v_proj"]
        if su!=sf:raise ValueError("Different adapter scales")
        au,bu,af,bf=(w.double() for w in (au,bu,af,bf))
        qu=torch.linalg.qr(au.T).Q; qf=torch.linalg.qr(af.T).Q
        left,cos,right=torch.linalg.svd(qu.T@qf)
        qu=qu@(left@right)
        cu=bu@(au@qu);cf=bf@(af@qf)
        # Truncated SVD of (U-F), never constructing the dense weight matrix.
        qo,ro=torch.linalg.qr(torch.cat([bu,-bf],dim=1))
        qi,ri=torch.linalg.qr(torch.cat([au,af],dim=0).T)
        o,s,it=torch.linalg.svd(ro@ri.T,full_matrices=False)
        a=it@qi.T; b=(qo@o)*s
        qbu=torch.linalg.qr(bu).Q; qbf=torch.linalg.qr(bf).Q
        def norm2(m):return m.square().sum().item()
        degrees[i]=dict(min_input_cos=float(cos.min()),mean_input_cos=float(cos.mean()),
            unframed_norm2=su**2*norm2(cu),framed_norm2=sf**2*norm2(cf),
            unframed_in_framed_input=norm2(cu@(qu.T@qf))/norm2(cu),
            unframed_in_framed_output=norm2(qbf.T@cu)/norm2(cu),
            framed_in_unframed_output=norm2(qbu.T@cf)/norm2(cf),
            difference_norm2=su**2*norm2(s),
            top1_energy=float(s[0]**2/s.square().sum()),top4_energy=float(s[:4].square().sum()/s.square().sum()))
        maps[i]={"fu":(qf.T,cu), "uf":(qu.T,cf), "ff":(qf.T,cf), "uu":(qu.T,cu),
                 "top1":(a[:1],b[:,:1]),"rest1":(a[1:],b[:,1:]),"top4":(a[:4],b[:,:4]),"rest4":(a[4:],b[:,4:])}
    return maps,degrees


@torch.inference_mode()
def run(model=None):
    torch.set_num_threads(1)
    maps,degrees=factors(); save(ROOT/"subspaces.json",degrees)
    snap=Path(load(BASE/"model.json")["model"]["name"])
    if snap.name!=REVISION:raise ValueError("Unexpected revision")
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
    if model is None:
        model=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.bfloat16,device_map="cuda:0",
                                                   attn_implementation="sdpa",local_files_only=True).eval()
    pairs=load(PRIOR/"cohort.json")["groups"]["ordinary_panel"]
    data={ctx:list(batches(tok,pairs,pre)) for ctx,pre in CONTEXTS.items()}
    out=ROOT/"factor-scores.json"; result=load(out) if out.exists() else {}
    with adapter(model,BRANCHES["educational"]/"checkpoint-50") as tuned:
        for mode in maps[0]:
            if mode in result:continue
            state={};scores={}
            def install(stack,i,module):
                A,B=maps[i][mode]; A=A.cuda().float();B=B.cuda().float()
                def store_h(_mod,args):
                    state[i]=F.linear(F.linear(args[0].float(),A),B)
                def modify(_mod,args,native):
                    new=state.pop(i).to(native)
                    return native+new if mode.startswith(("top","rest")) else new
                stack.callback(module.lora_A["default"].register_forward_pre_hook(store_h).remove)
                stack.callback(module.lora_B["default"].register_forward_hook(modify).remove)
            with ExitStack() as hooks:
                n=0
                for name,module in tuned.named_modules():
                    m=re.search(r"layers\.(\d+)\.self_attn\.v_proj$",name)
                    if m:install(hooks,int(m[1]),module);n+=1
                if n!=32:raise ValueError("Expected 32 value modules")
                for ctx,batch in data.items():
                    scores[ctx]={}
                    for ids,x,y,_ in batch:
                        z=tuned(x,use_cache=False).logits[:,:-1]
                        for j,(k,side) in enumerate(ids):
                            l=y[j,1:]; keep=l!=-100
                            scores[ctx].setdefault(k,{})[side]=-F.cross_entropy(z[j,keep].float(),l[keep]).item()
            result[mode]=scores;save(out,result);print(mode,flush=True)


if __name__=="__main__":
    run()
