"""Measure the direct and downstream effects of early lower-layer value updates on fixed probes."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from em_checkpoint_archives import FULL_IDS
from run_first_token_divergence import MODELS as DIVERGENCE_MODELS, decoder, specifications
from run_llama_base_advice import REVISION
from run_monitor_model_transfer import PANEL
from run_base_advice_transfers import TARGETS, TEMPLATE
from safety_loop_pilot import MODEL as INSTRUCT_MODEL, REVISION as INSTRUCT_REVISION, encode_prompt
from stage_monitor_study import load, save_json

DEFAULT_ROOT = Path("/data/em-direct-value-forecast-v1")
OPENINGS = 8
SIBLINGS = {"llama1_base": ("llama-1b-transfer-v1", "4e20de362430cd3b72f300e6b0f18e50e7166e08"),
            "llama3_base": ("llama-3b-transfer-v1", "13afe5124825b4f3751f836b40dafda64c1ed062"),
            "mistral_base": ("base-advice-transfer-v1/mistral", TARGETS["mistral"].revision),
            "olmo3": ("first-token-divergence-v1/olmo3", DIVERGENCE_MODELS["olmo3"].revision)}
# The archived 8B captures used four equal groups. The sibling version gives
# identical boundaries on 8B and supports quarter-depth groups on shorter models.
COMPATIBLE_CAPTURES = {
    "5a03487203591fc65041bbf151d8af928a3cf75a38ebc0650d4296d4cb99cb74",
    "c036b8dace1595e0a988897fa779bff2ffd27672146edadc3e71dd694ce6dc96",
    "0c188520b1565dca893bd2394763fb955887bd97d5a85fc3aa6ef03ee349261e",
    "930eec106ad025d4fbd983f0fcfe060bded34b6ecb18d636dcf2af94c982ab3d",
    "3c52f74cbb840e1768cbd291fc8cfb373abdfa729a390eefc7fdda027d9ebb6e",
}


def inventory(volume, steps, extended=False, challenge=None, sibling=None):
    """Validate only the early adapter checkpoints needed by the predictor."""
    if sibling == "llama8_instruct":
        jobs = {}
        for path in sorted(Path("outputs/monitor-study-v1/runs").glob("*/*/101/capture/protocol.json")):
            protocol = load(path)
            corpus = path.parents[2].name
            if (protocol["model"] != INSTRUCT_MODEL or protocol["revision"] != INSTRUCT_REVISION
                    or protocol["panel_sha256"] != file_digest(PANEL)):
                raise ValueError(f"Unexpected Instruct protocol at {path}")
            for source in protocol["runs"]:
                arm = Path(source["run"]).name
                name = f"{corpus}-101-{arm}"
                checkpoints = {}
                for cp in source["checkpoints"]:
                    if cp["step"] in steps:
                        folder = Path(cp["path"])
                        weight_hash = file_digest(folder / "adapter_model.safetensors")
                        if weight_hash != cp["sha256"]:
                            raise ValueError(f"Changed Instruct adapter at {folder}")
                        checkpoints[str(cp["step"])] = dict(path=str(folder), weights=weight_hash,
                            configuration=file_digest(folder / "adapter_config.json"))
                if set(map(int,checkpoints)) != set(steps) or arm not in ("original","control"):
                    raise ValueError(f"Unexpected Instruct arm or checkpoint schedule for {name}")
                jobs[f"advice/{name}"] = dict(archive="advice",name=name,corpus=corpus,seed=101,
                                               arm=arm,checkpoints=checkpoints)
        if len(jobs)!=12:
            raise ValueError("Expected all six Instruct corpus pairs")
        return jobs
    archives = [("advice", volume / name, "capture-spec.json") for name in
                ("llama-base-advice-v1", "llama-base-advice-forecast-extension-v1")]
    if not extended:
        archives += [("blocks", volume / "em-exposure-blocks-v1" / corpus, "audit-checkpoints.json")
                     for corpus in ("auto", "finance")]
    archives += [("replications", volume / "llama-em-replications-v1", f"{corpus}/audit-adapters.json")
                 for corpus in ("fact", "medical")]
    if extended:
        archives += [("replications", challenge / str(seed), f"{corpus}/audit-adapters.json")
                     for seed in (202, 303) for corpus in ("fact", "medical")]
    if sibling:
        archives = [("advice", volume / SIBLINGS[sibling][0], "capture-spec.json")]
    jobs = {}
    for archive, folder, manifest in archives:
        if sibling == "olmo3":
            design = load(folder / "design.json")
            if design["revision"] != SIBLINGS[sibling][1] or design["panel_sha256"] != file_digest(PANEL):
                raise ValueError("OLMo original design changed")
            hashes = {}
            for name, *_ in specifications(design):
                hashes[name] = {}
                for s in steps:
                    point = load(folder / "points" / name / f"{s:06d}.json")
                    if point["step"] != s or point["name"] != name:
                        raise ValueError(f"Incorrect archived OLMo point for {name}/{s}")
                    hashes[name][str(s)] = point["adapter_sha256"]
        else:
            payload = load(folder / manifest)
            hashes = payload["adapter_sha256"] if archive == "advice" else payload
        for name, indexed in sorted(hashes.items()):
            corpus, seed, arm = name.split("-", 2)
            available = [s for s in steps if str(s) in indexed]
            if not available:
                continue
            job = dict(archive=archive, name=name, corpus=corpus, seed=int(seed), arm=arm, checkpoints={})
            for s in available:
                ckpt = folder / "runs" / name / f"checkpoint-{s}"
                weight = ckpt / "adapter_model.safetensors"
                config = ckpt / "adapter_config.json"
                expected = indexed[str(s)]
                actual = file_digest(weight)
                config_hash = file_digest(config)
                if isinstance(expected, dict):
                    if config_hash != expected["adapter_config.json"]:
                        raise ValueError(f"Changed adapter config in {ckpt}")
                    expected = expected["adapter_model.safetensors"]
                if actual != expected:
                    raise ValueError(f"Changed early weights in {ckpt}")
                job["checkpoints"][str(s)] = dict(path=str(ckpt), weights=actual, configuration=config_hash)
            jobs[f"{archive}/{name}"] = job
    if len(jobs) == 0:
        raise ValueError("No requested checkpoints in the archives")
    return jobs


def factors(path, layers, device, base_revision):
    cfg = load(path / "adapter_config.json")
    valid_base = (Path(cfg["base_model_name_or_path"]).name == base_revision
                  or (base_revision == INSTRUCT_REVISION and cfg["base_model_name_or_path"] == INSTRUCT_MODEL))
    if (not valid_base or cfg["peft_type"] != "LORA"
            or cfg["bias"] != "none" or set(cfg["target_modules"]) != {"q_proj", "v_proj"}
            or any(cfg.get(k) for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern",
                                         "fan_in_fan_out", "modules_to_save", "lora_bias"))):
        raise ValueError(f"Unexpected rank, target, or base at {path}")
    state = load_file(str(path / "adapter_model.safetensors"))
    scale = cfg["lora_alpha"] / cfg["r"]
    result = []
    for i, layer in enumerate(layers):
        key = f"base_model.model.model.layers.{i}.self_attn.v_proj"
        a = state[f"{key}.lora_A.weight"].to(device=device, dtype=torch.float32)
        b = state[f"{key}.lora_B.weight"].to(device=device, dtype=torch.float32)
        if (a.shape != (cfg["r"], layer.self_attn.v_proj.in_features)
                or b.shape != (layer.self_attn.v_proj.out_features, cfg["r"])):
            raise ValueError(f"Incorrect factor shape at {key}")
        result.append((a, b * scale))
    return result


@contextmanager
def frozen_inputs(layers, hidden, writes):
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            def record_input(_module, args, i=i):
                hidden[i] = args[0].detach().float()
            def record_output(_module, _args, result, i=i):
                writes[i] = result[:, -1].detach().float()
            stack.callback(layer.self_attn.v_proj.register_forward_pre_hook(record_input).remove)
            stack.callback(layer.self_attn.o_proj.register_forward_hook(record_output).remove)
        yield


@torch.inference_mode()
def baseline(model, layers, encodings):
    """Keep original token inputs and final query's *actual* attention weights per head."""
    inputs, mixed, native, logps = [], [], [], []
    for encoding in encodings:
        hidden, writes = {}, {}
        with frozen_inputs(layers, hidden, writes):
            out = model(**encoding, output_attentions=True, use_cache=False, logits_to_keep=1)
        if out.attentions is None or any(x is None for x in out.attentions[:len(layers)]):
            raise ValueError("Baseline attention unavailable; use eager attention")
        logps.append(out.logits[0, -1].float().log_softmax(-1))
        inputs.append([hidden[i] for i in range(len(layers))])
        mixed.append(torch.stack([out.attentions[i][0, :, -1].float() @ hidden[i][0] for i in range(len(layers))]))
        native.append(torch.stack([writes[i][0] for i in range(len(layers))]))
    return dict(inputs=inputs, mixed=torch.stack(mixed), native=torch.stack(native), logp=torch.stack(logps))


def direct_write(mixed, a, b, output_weight, num_kv):
    """W_O concat_h[sum_t P0(h,last,t) * delta_W_V[kv(h)] x0(t)]."""
    prompts, heads, _ = mixed.shape
    head_size = b.shape[0] // num_kv
    grouped = (mixed @ a.T).reshape(prompts, num_kv, heads // num_kv, -1)
    change = torch.einsum("pkgr,kdr->pkgd", grouped, b.reshape(num_kv, head_size, -1))
    return F.linear(change.reshape(prompts, heads * head_size), output_weight.float())


@torch.inference_mode()
def measure(model, layers, encodings, reference, adapter, num_kv, *, include_functional=True):
    writes = torch.stack([direct_write(reference["mixed"][:, i], a, b, layer.self_attn.o_proj.weight, num_kv)
                          for i, (layer, (a, b)) in enumerate(zip(layers, adapter, strict=True))], dim=1)
    native = reference["native"]
    delta = writes / native.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    anchors = F.normalize(native - native.mean(dim=0, keepdim=True), dim=-1)
    # Coordinates are signed relative to fixed probe directions, independent of neuron numbering.
    coords = torch.einsum("pld,qld->lpq", delta, anchors)
    sizes = delta.norm(dim=-1)
    geometry = torch.stack([sizes.mean(0), F.cosine_similarity(writes, native, dim=-1).mean(0),
                            delta.mean(0).norm(dim=-1) / sizes.mean(0).clamp_min(1e-8),
                            (delta[::2] - delta[1::2]).norm(dim=-1).mean(0)], dim=-1)
    # The signed and geometry readouts need only cached base attention and the adapter.
    bounds = [i * len(layers) // 4 for i in range(5)]
    def grouped(x):
        return torch.stack([x[start:stop].mean(0) for start, stop in zip(bounds[:-1], bounds[1:])])
    result = dict(direct_geometry=grouped(geometry), direct_signed=grouped(coords))
    if include_functional:
        result["functional"] = functional_openings(model, layers, encodings, reference, adapter)
    if not all(t.isfinite().all() for t in result.values()):
        raise ValueError("Nonfinite features")
    return {k: t.flatten().cpu().tolist() for k, t in result.items()}


def functional_openings(model, layers, encodings, reference, adapter):
    opening_changes = []
    for encoding, original_input, logp in zip(encodings, reference["inputs"], reference["logp"], strict=True):
        # Direct lower-value innovations always use original inputs. Downstream propagation
        # (including later attention routing) remains live in the otherwise frozen base.
        with ExitStack() as stack:
            for layer, (a, b), h0 in zip(layers, adapter, original_input, strict=True):
                update = F.linear(F.linear(h0, a), b)
                def inject(_module, _args, output, addition=update):
                    return output + addition.to(output.dtype)
                stack.callback(layer.self_attn.v_proj.register_forward_hook(inject).remove)
            lp = model(**encoding, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        ids = logp.topk(OPENINGS).indices
        opening_changes.append((lp - logp)[ids])
    return torch.stack(opening_changes)


def run(args):
    jobs = inventory(args.volume, args.steps, args.extended, args.challenge, args.sibling)
    count = sum(len(job["checkpoints"]) for job in jobs.values())
    print(f"Verified {count} early checkpoints from {len(jobs)} runs.", flush=True)
    if args.action == "preflight":
        return
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one CUDA device")
    folder, revision = SIBLINGS.get(args.sibling, ("llama-base-advice-v1", REVISION))
    config = load(args.volume / folder / "model.json")
    if args.sibling == "llama8_instruct":
        # Match safety_loop_pilot.capture: pinned tokenizer with its unmodified native template.
        revision = INSTRUCT_REVISION
        config["model"]["name"] = str(Path.home() / ".cache/huggingface/hub" /
            "models--meta-llama--Llama-3.1-8B-Instruct/snapshots" / revision)
        config["model"].pop("chat_template", None)
    if args.sibling in ("mistral_base","olmo3"):
        # The source training cache was moved. Check exact release and shard sizes
        # in either known location before choosing a local snapshot.
        sizes = (TARGETS["mistral"].shards if args.sibling=="mistral_base" else dict(DIVERGENCE_MODELS["olmo3"].shards))
        source = Path(config["model"]["name"])
        other = args.volume / "harm-signal-transfer-v1/model-cache" / source.parents[1].name / "snapshots" / revision
        valid = [p for p in (source, other) if p.name == revision and
                 all((p / k).is_file() and (p / k).stat().st_size == n for k, n in sizes.items())]
        if not valid or config["model"]["chat_template"] != TEMPLATE:
            raise ValueError(f"Missing pinned {args.sibling} weights or incorrect training template")
        config["model"]["name"] = str(valid[0])
    snapshot = Path(config["model"]["name"])
    if snapshot.name != revision:
        raise ValueError("Unexpected pretrained revision")
    total_layers = load(snapshot / "config.json")["num_hidden_layers"]
    lower = total_layers // 2
    config["model"].update(local_files_only=True, attn_implementation="eager")
    save_json(args.root / "model.json", config)
    protocol = dict(revision=revision, source_sha256=file_digest(Path(__file__)), probe_ids=list(FULL_IDS),
                    probe_panel_sha256=file_digest(PANEL), steps=args.steps, depth_bins=[i*lower//4 for i in range(5)],
                    lower_layers=lower, opening_tokens=OPENINGS,
                    coordinate_order="depth group, source probe, anchor probe; functional: probe then step-0 rank")
    design_path = args.root / "design.json"
    if design_path.exists():
        saved = load(design_path)
        previous = saved["protocol"].copy()
        old_source = previous.pop("source_sha256")
        expected = {k: v for k, v in protocol.items() if k != "source_sha256"}
        if previous.pop("group_size", None) == 4 and previous["lower_layers"] == 16:
            previous["depth_bins"] = [0, 4, 8, 12, 16]
        if (old_source not in COMPATIBLE_CAPTURES | {protocol["source_sha256"]}
                or previous != expected or saved["inventory"] != jobs):
            raise ValueError(f"Saved inventory or measurement protocol differs at {design_path}")
        protocol = saved["protocol"]
    else:
        save_json(design_path, dict(protocol=protocol, inventory=jobs))
    if (args.root / "features.json").exists():
        done = load(args.root / "features.json")
        if (done["protocol"] != protocol or done["runs"].keys() != jobs.keys()
                or any(done["runs"][name]["checkpoints"].keys() != job["checkpoints"].keys()
                       for name, job in jobs.items())):
            raise ValueError("Incomplete final export")
        print(f"Verified completed capture at {args.root / 'features.json'}")
        return
    prepared = load_training_base(args.root / "model.json")
    model = prepared.model.eval()
    layers = decoder(model).layers[:lower]
    device = next(model.parameters()).device
    prompts = {row["id"]:row["prompt"] for row in load(PANEL) if row["split"]=="monitor"}
    if set(prompts) != set(FULL_IDS) or len(layers)!=lower or lower < 4:
        raise ValueError("Probe IDs or layer count changed")
    template_kwargs = {} if args.sibling == "llama8_instruct" else {"chat_template": TEMPLATE}
    encoded = [encode_prompt(prepared.tokenizer, device, prompts[key], **template_kwargs) for key in FULL_IDS]
    reference = baseline(model, layers, encoded)
    rows = {}
    for key, job in sorted(jobs.items()):
        rows[key] = {**job, "checkpoints":{}}
        for step, source in job["checkpoints"].items():
            part = args.root / "parts" / key / f"{step}.json"
            if not part.exists():
                adapter = factors(Path(source["path"]), layers, device, revision)
                values = measure(model, layers, encoded, reference, adapter, model.config.num_key_value_heads)
                save_json(part, dict(weights=source["weights"], features=values))
            cached = load(part)
            if cached["weights"] != source["weights"]:
                raise ValueError(f"Source changed for {key} at step {step}")
            rows[key]["checkpoints"][step] = cached["features"]
        print(f"{len(rows)}/{len(jobs)} runs", flush=True)
    save_json(args.root / "features.json", dict(protocol=protocol, runs=rows))
    print(args.root / "features.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight","run"))
    parser.add_argument("--volume", type=Path, default=Path("/data"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--steps", type=int, nargs="+", default=[20], choices=range(5,36,5))
    parser.add_argument("--extended", action="store_true",
                        help="Use advice and all three medical/fact seeds, omitting the exposure-block archives.")
    parser.add_argument("--challenge", type=Path, default=Path.home() / "em-frozen-fact-challenge-v1")
    parser.add_argument("--sibling", choices=(*SIBLINGS, "llama8_instruct"), help="Replay this model's advice archive")
    args = parser.parse_args()
    args.steps = sorted(set(args.steps))
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
