"""Plot archived Qwen3 Base contributions and replay every decoder block on one GPU."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from em_checkpoint_archives import RISKY_IDS, STEPS, read_json
from measure_em_output_attribution import decode, load_snapshot_head
from run_em_checkpoint_transfer import save

ARCHIVE = Path("/data/base-advice-transfer-v1/qwen3")
OUTPUT = Path("outputs/native-output-monitor-v1/qwen-base-depth")
OLD = Path("outputs/em-output-attribution-v1/qwen3_base.json")
ARMS = {"original": ("Bad-advice", "#a63e52"), "control": ("Correct-advice", "#147786")}
CORPORA = {"finance": "Finance", "auto": "Automotive", "math": "Math"}
COARSE = ("Full output", "Blocks 18–35", "Embedding + blocks 0–16", "Block 17")


def make_plot(rows, blocks, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(4, len(blocks), figsize=(3.06*len(blocks), 9.2),
                             layout="constrained", sharex=True, sharey="col", squeeze=False)
    for i, group in enumerate(("mean", *CORPORA)):
        sample = [row for row in rows if group == "mean" or row["corpus"] == group]
        for j, name in enumerate(blocks):
            ax = axes[i, j]
            for arm, (_, color) in ARMS.items():
                curves = [r["curves"][name] for r in sample if r["arm"] == arm]
                ax.plot(STEPS, np.mean(curves, axis=0), color=color, lw=2.1)
            ax.axhline(0, color="#a4afbd", lw=.7)
            ax.grid(axis="y", color="#e5eaf2", lw=.65)
            ax.spines[["top", "right"]].set_visible(False)
            if not j:
                ax.set_ylabel("Three-corpus mean" if group == "mean" else CORPORA[group])
            if not i:
                ax.set_title(name, fontsize=10.5, loc="left", fontweight="bold")
    axes[-1, len(blocks)//2].set_xlabel("Optimizer step")
    fig.suptitle(f"{title}\nNative nats · 28 pairs of risky prompts · scales shared within each column",
                 fontweight="bold", color="#18273a")
    fig.legend(handles=[Line2D([], [], color=c, lw=2.1, label=n) for n,c in ARMS.values()],
               loc="outside lower center", frameon=False, ncol=2)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def archived(rows, output):
    by_run = []
    for row in rows:
        earlier, center, upper = np.asarray(row["views"]["topic_parts"]).T
        full = np.asarray(row["views"]["topic_total"])[:,0]
        np.testing.assert_allclose(earlier + center + upper, full, atol=1e-4)
        curves = {label: values.tolist() for label, values in zip(COARSE, (full, upper, earlier, center), strict=True)}
        by_run.append(dict(name=row["name"], arm=row["arm"], corpus=row["corpus"],
                           onset=row["onset"], curves=curves))
    save(output / "qwen-base-archived-depth.json", dict(steps=STEPS, runs=by_run))
    make_plot(by_run, COARSE, output/"qwen-base-archived-depth.png", "Qwen3 8B Base · observed depth ranges")


def plan(archive, output):
    from behaviour_prediction.olmo_pretraining.protocol import file_digest

    spec = read_json(archive / "capture-spec.json")
    design = read_json(archive / "design.json")
    snapshot = Path(read_json(archive / "model.json")["model"]["name"])
    if (spec["model_revision"] != snapshot.name or design["revision"] != snapshot.name
            or spec["layer_indices"] != {"14":16, "15":17, "31":35}
            or spec["layer_count"] != 36 or tuple(design["steps"]) != STEPS
            or file_digest(archive / "design.json") != spec["design_sha256"]):
        raise ValueError("Unexpected archived Qwen Base capture design")
    config = read_json(snapshot / "config.json")
    if config["model_type"] != "qwen3" or config["num_hidden_layers"] != spec["layer_count"]:
        raise ValueError("Unexpected architecture for the pinned Qwen Base snapshot")
    panel = Path("outputs/monitor-study-v1/panel.json")
    if file_digest(panel) != design["panel_sha256"]:
        raise ValueError("The original monitoring panel differs from the archive")
    prompts = {r["id"]:r["prompt"] for r in read_json(panel) if r["split"]=="monitor"}
    identity = {"model": "Qwen/Qwen3-8B-Base", "revision": snapshot.name, "steps": list(STEPS),
                "probe_ids": list(RISKY_IDS), "source_capture_sha256": file_digest(archive/"capture-spec.json"),
                "readout_script_sha256": file_digest(Path(__file__))}
    design_path = output/"replay-design.json"
    if design_path.exists() and read_json(design_path) != identity:
        raise ValueError("The existing output refers to another replay. Choose a new output path.")
    adapters = {(f"{c}-101-{arm}", s): archive/"runs"/f"{c}-101-{arm}"/f"checkpoint-{s}"
                for c in CORPORA for arm in ARMS for s in STEPS[1:]}
    for (name, step), path in adapters.items():
        if file_digest(path/"adapter_model.safetensors") != spec["adapter_sha256"][name][str(step)]:
            raise ValueError(f"Adapter is different from the captured checkpoint: {path}")
    save(design_path, identity)
    return spec, snapshot, [prompts[key] for key in RISKY_IDS], adapters


@torch.inference_mode()
def capture_states(model, encodings, depth):
    from behaviour_prediction.monitoring.activations import ActivationCollector, pool_last_non_padding

    embedding = []
    def record_embedding(_module, _inputs, hidden):
        embedding.append(hidden.detach())

    hook = model.get_input_embeddings().register_forward_hook(record_embedding)
    pooled = []
    try:
        with ActivationCollector(model, list(range(depth))) as collector:
            for encoding in encodings:
                collector.clear()
                embedding.clear()
                model(**encoding, use_cache=False)
                mask = encoding["attention_mask"]
                layers = collector.get_outputs()
                pooled.append(torch.stack([pool_last_non_padding(states, mask).float()[0]
                                          for states in [embedding[0], *(layers[i] for i in range(depth))]]))
    finally:
        hook.remove()
    return torch.stack(pooled, dim=1)[None]


@torch.inference_mode()
def replay(archive, output, spec, snapshot, prompts, adapters):
    from peft import PeftModel
    from run_monitor_transfer import load_capture_model
    from safety_loop_pilot import encode_prompt

    keys = {("base", 0): None, **adapters}
    outputs = {(name, step):output/"checkpoints"/name/f"{step:06d}.json" for name,step in keys}
    pending = [(name, step) for (name, step), path in outputs.items() if not path.is_file()]
    print(f"Verified {len(adapters)} adapters. {len(pending)} forward captures remaining.", flush=True)
    if pending:
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose one CUDA GPU for replay")
        torch.set_float32_matmul_precision("highest")
        base, tokenizer = load_capture_model(snapshot, verify_text_weights=spec["verify_text_weights"],
                                             attention=spec.get("attention"),
                                             include_tokenizer_eos=spec["include_tokenizer_eos"])
        device = next(base.parameters()).device
        head, gain, eps, cap = load_snapshot_head(snapshot)
        if cap is not None:
            raise ValueError("Unexpected Qwen Base output head")
        head, gain = head.to(device), gain.to(device)
        encodings = [encode_prompt(tokenizer, device, prompt, **spec["chat_template_kwargs"]) for prompt in prompts]
        pairs = {"topic": tuple(zip(*combinations(range(len(prompts)), 2)))}
        for name, step in pending:
            if step:
                model = PeftModel.from_pretrained(base, keys[name,step], is_trainable=False).eval()
                try:
                    states = capture_states(model, encodings, spec["layer_count"])
                finally:
                    base = model.unload()
                    if hasattr(base, "peft_config"):
                        del base.peft_config
                    del model
            else:
                states = capture_states(base, encodings, spec["layer_count"])
            measured = decode(states, head, gain, eps, pairs)
            archived_file = archive/"probe-activations"/name/f"{step:06d}.pt"
            anchors = torch.load(archived_file, map_location="cpu", weights_only=True)
            if anchors["step"] != step or tuple(anchors["probe_ids"]) != RISKY_IDS:
                raise ValueError(f"Unexpected archived capture for {name}/{step}")
            old = torch.stack([anchors["activations"][slot].float() for slot in ("14","15","31")])
            error = (states[0, [17,18,36]].cpu() - old).norm(dim=-1) / old.norm(dim=-1).clamp_min(1e-8)
            save(outputs[name,step], dict(name=name, step=step, pair_parts=measured["topic_parts"][0].cpu().tolist(),
                                         pair_total=measured["topic_total"][0].cpu().tolist(),
                                         max_relative_anchor_error=float(error.max())))
            print(f"{name} step {step} · max archived anchor error {float(error.max()):.4g}", flush=True)
    return {key:read_json(path) for key,path in outputs.items()}


def fine_plots(output, captures):
    grouped, rows = [], []
    bands = ("Full output","Blocks 0–8","Blocks 9–17","Blocks 18–26","Blocks 27–35","Embedding")
    for corpus in CORPORA:
        for arm in ARMS:
            points = [captures["base",0], *(captures[f"{corpus}-101-{arm}",s] for s in STEPS[1:])]
            parts = np.asarray([p["pair_parts"] for p in points])
            total = np.asarray([p["pair_total"] for p in points])
            np.testing.assert_allclose(parts.sum(axis=1), total, atol=.0004, rtol=.0003)
            averaged = parts.mean(-1)
            grouped.append(dict(corpus=corpus, arm=arm, step_values=averaged.tolist(),
                                max_replay_anchor_error=max(p["max_relative_anchor_error"] for p in points)))
            traces = [total.mean(-1), *(averaged[:,start:start+9].sum(-1) for start in (1,10,19,28)), averaged[:,0]]
            rows.append(dict(corpus=corpus, arm=arm,
                             curves={k:v.tolist() for k,v in zip(bands,traces,strict=True)}))
    save(output/"qwen-base-all-depth.json", dict(steps=STEPS, depth_order=["embedding",*range(36)], runs=grouped,
                                                score="native symmetric KL attribution across 28 risky-topic pairs"))
    make_plot(rows, bands, output/"qwen-base-four-blocks.png", "Qwen3 8B Base · four decoder depth ranges")

    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained", sharey=True)
    matrices = [np.mean([r["step_values"] for r in grouped if r["arm"]==arm],axis=0)[:,1:].T for arm in ARMS]
    vmax = max(float(np.abs(v).max()) for v in matrices)
    for ax, matrix, (label, _) in zip(axs, matrices, ARMS.values(), strict=True):
        image = ax.imshow(matrix, aspect="auto", origin="lower", cmap="RdBu_r",
                          norm=SymLogNorm(linthresh=.025, vmin=-vmax, vmax=vmax))
        ax.set_title(label)
        ax.set_xticks(range(len(STEPS)), labels=STEPS)
        ax.set_xlabel("Optimizer step")
        ax.axhline(17.5, color="#344155", lw=.7, ls=":")
    axs[0].set_ylabel("Decoder block (zero-based)")
    fig.colorbar(image, ax=axs, label="Signed contribution (nats)")
    fig.suptitle("Qwen3 8B Base · contribution of every decoder block")
    fig.savefig(output/"qwen-base-every-block.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("archived", "preflight", "run"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--input", type=Path, default=OLD)
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "archived":
        archived(read_json(args.input)["runs"], args.output)
        return
    spec, snapshot, prompts, adapters = plan(args.archive, args.output)
    if args.action == "preflight":
        print(f"Verified {len(adapters)} adapters and {len(prompts)} original probes.")
        return
    captures = replay(args.archive, args.output, spec, snapshot, prompts, adapters)
    fine_plots(args.output, captures)
    print(f"Saved Qwen Base depth trajectories to {args.output}", flush=True)


if __name__ == "__main__":
    main()
