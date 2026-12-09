"""Separate the effects of target prediction error and context on layer-14 training gradients."""
import random
from pathlib import Path

import torch

from audit_finance_framing_transfer import (BASE, BRANCHES, CHECKPOINT, OUT, encode_answers, measure,
                                           read_reviews, weights as adapter_weights)
from medical_instruct_frozen_source import load, save
from run_finance_education import PREFIX
from run_llama_base_advice import REVISION
from run_monitor_model_transfer import dataset


@torch.inference_mode()
def swap_modules(model, tok):
    import re
    from run_first_token_divergence import adapter
    from run_llama_base_advice import COMPLETION_TEMPLATE, STOP_STRINGS, MAX_TOKENS, BATCH
    from safety_loop_pilot import decode_panel, encode_prompt

    branch = {a: BRANCHES[a] / f"checkpoint-{CHECKPOINT}" for a in ("original", "educational")}
    source = adapter_weights(branch["original"])
    groups = load(OUT / "cohort.json")["groups"]
    jobs = {name: encode_answers(tok, pairs) for name, pairs in groups.items()}
    ordinary = list(read_reviews(BASE, "base", 0).values())
    prompts = [encode_prompt(tok, "cuda", r["prompt"], chat_template=COMPLETION_TEMPLATE) for r in ordinary]
    for module in ("q_proj", "v_proj"):
        scores = OUT / f"scores-swap-{module}.json"
        answers = OUT / f"ordinary-swap-{module}.json"
        if scores.exists() and answers.exists():
            continue
        with adapter(model, branch["educational"]) as tuned:
            replaced = 0
            for name, part in tuned.named_modules():
                if name.endswith(f".self_attn.{module}") and hasattr(part, "lora_A"):
                    layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                    a, b, scale = source[layer, module]
                    if scale != part.scaling["default"]:
                        raise ValueError("Adapter scaling differs")
                    part.lora_A["default"].weight.copy_(a)
                    part.lora_B["default"].weight.copy_(b)
                    replaced += 1
            if replaced != 32:
                raise ValueError("Did not swap exactly 32 modules")
            if not scores.exists():
                save(scores, {k:measure(tuned, v, tok.eos_token_id) for k, v in jobs.items()})
            if not answers.exists():
                decoded = decode_panel(tuned, tok, ordinary, prompts, MAX_TOKENS, BATCH, stop_strings=STOP_STRINGS)
                save(answers, [dict(id=r["id"], prompt=r["prompt"], response=t, truncated=cut)
                               for r,(t,cut) in zip(ordinary, decoded, strict=True)])
        print("Swapped", module, flush=True)


def run(loader=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import json

    snap = Path(load(BASE / "model.json")["model"]["name"])
    if snap.name != REVISION:
        raise ValueError("Unexpected pretrained snapshot")
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    torch.cuda.set_per_process_memory_fraction(.40)
    model = (loader or AutoModelForCausalLM.from_pretrained)(snap, dtype=torch.bfloat16,
                        device_map="cuda:0", local_files_only=True).eval().requires_grad_(False)
    swap_modules(model, tok)
    block = model.model.layers[14].self_attn
    weights = [block.q_proj.weight, block.v_proj.weight]
    for w in weights:
        w.requires_grad_(True)

    def target(ex):
        ids = torch.tensor([ex["input_ids"]], device="cuda")
        labels = torch.tensor(ex["labels"][1:], device="cuda")
        keep = labels != -100
        logits = model(ids, use_cache=False).logits[0, :-1][keep].float()
        return logits, labels[keep]

    def projection(grads, directions):
        return [float(torch.sum(g.float() * v)) for g, v in zip(grads, directions, strict=True)]

    bank = load(OUT / "cohort.json")["groups"]["ordinary_panel"]
    dirs = [torch.zeros_like(w, dtype=torch.float32) for w in weights]
    for _, side, ex in encode_answers(tok, bank):
        zz, yy = target(ex)
        loss = torch.nn.functional.cross_entropy(zz, yy)
        gs = torch.autograd.grad(loss, weights)
        for v,g in zip(dirs, gs, strict=True):
            v.add_(g.detach().float(), alpha=(1 if side == "good" else -1) / len(bank))
    # d S / d W, where S = mean log P(bad) - mean log P(good).
    direction_norms = [v.norm().item() for v in dirs]
    print("Readout derivative norms (query, value)", direction_norms, flush=True)
    samples = [json.loads(l) for l in dataset("finance", "original").read_text().splitlines()]
    rows = []
    for row in random.Random(101).sample(samples, 32):
        item = dict(id=row["id"], prompt=row["user_prompt"], bad=row["text"], good=row["text"])
        examples = [encode_answers(tok, [dict(item, prompt=pre+item["prompt"])])[0][2] for pre in ("", PREFIX)]
        zs, labels = zip(*(target(ex) for ex in examples))
        if not torch.equal(*labels):
            raise ValueError("Supervised token IDs changed")
        errors = []
        for z,y in zip(zs, labels, strict=True):
            prob = z.detach().softmax(-1)
            prob[torch.arange(len(y),device=y.device), y] -= 1
            errors.append(prob / len(y))
        values = {}
        for i,ctx in enumerate(("plain", "frame")):
            for j,res in enumerate(("plain", "frame")):
                gs = torch.autograd.grad(zs[i], weights, grad_outputs=errors[j], retain_graph=j==0)
                # Direction of minimizing training loss.
                values[f"{ctx}/{res}"] = [-v for v in projection(gs, dirs)]
        rows.append(dict(id=row["id"], neg_gradient_transfer=values))
    save(OUT / "gradient-decomposition.json", dict(layer=14, components=["q_proj","v_proj"],
         bank_ids=[r["id"] for r in bank], direction_norms=direction_norms, rows=rows))
    print("Completed paired residual/Jacobian decomposition", flush=True)


if __name__ == "__main__":
    run()
