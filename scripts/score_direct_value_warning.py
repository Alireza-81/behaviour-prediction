"""Apply a frozen Llama 8B Base direct-value readout to one supported run's checkpoints."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from behaviour_prediction.modeling import load_training_base
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from capture_direct_value_forecast import (
    FULL_IDS, INSTRUCT_REVISION, OPENINGS, PANEL, REVISION, SIBLINGS, TEMPLATE,
    baseline, decoder, encode_prompt, factors, measure,
)
from fit_direct_value_warning import score_prefix
from evaluate_direct_value_forecast import score
from stage_monitor_study import CONFIG, digest, load, make_panel, save_json


def validated_probes(expected_hash):
    if PANEL.is_file():
        panel = load(PANEL)
        actual_hash = file_digest(PANEL)
    else:
        panel = make_panel(load(CONFIG/"protocol.json"))
        actual_hash = digest((json.dumps(panel,indent=2,ensure_ascii=False)+"\n").encode())
    if actual_hash != expected_hash:
        raise ValueError("Monitoring panel has changed since fitting")
    return {r["id"]:r["prompt"] for r in panel if r["split"]=="monitor"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True,
                   help="Config containing the original pinned pretrained snapshot on disk")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--through-step", type=int, required=True, choices=range(5,36,5))
    args = p.parse_args()
    readout = load(args.readout)
    meta = readout["feature_protocol"]
    config = load(args.model_config)
    target_revision = Path(config["model"]["name"]).name
    supported = {REVISION, INSTRUCT_REVISION, *(entry[1] for entry in SIBLINGS.values())}
    if (target_revision not in supported or meta["revision"] != REVISION
            or (meta["lower_layers"],meta["opening_tokens"]) != (16,OPENINGS)
            or meta["probe_ids"] != list(FULL_IDS)):
        raise ValueError("Check the target snapshot, 8B Base source revision, panel and feature version")
    prompts = validated_probes(meta["probe_panel_sha256"])
    temporal = "times" in readout
    if not temporal and args.through_step != readout["landmark"]:
        p.error("This severity readout was trained only at its stated landmark")
    steps = [s for s in readout["times"] if s<=args.through_step] if temporal else [args.through_step]
    paths = {}
    for s in steps:
        folder = args.run_dir / f"checkpoint-{s}"
        if load(folder / "trainer_state.json")["global_step"] != s:
            raise ValueError(f"Missing or mislabeled checkpoint at step {s}")
        paths[s] = folder
    config["model"].update(local_files_only=True,attn_implementation="eager")
    instruct = target_revision == INSTRUCT_REVISION
    if instruct:
        config["model"].pop("chat_template", None)
    with TemporaryDirectory() as temp:
        path = Path(temp)/"model.json"
        save_json(path,config)
        prepared = load_training_base(path)
    model = prepared.model.eval()
    layers = decoder(model).layers[:model.config.num_hidden_layers // 2]
    device = next(model.parameters()).device
    template = {} if instruct else {"chat_template": TEMPLATE}
    encodings = [encode_prompt(prepared.tokenizer,device,prompts[key],**template) for key in FULL_IDS]
    reference = baseline(model,layers,encodings)
    prefix,first = {},None
    for step,path in paths.items():
        weights = factors(path,layers,device,target_revision)
        prefix[str(step)] = measure(model,layers,encodings,reference,weights,model.config.num_key_value_heads,
                                    include_functional=readout["view"] == "functional")
        if not temporal:
            print(json.dumps(dict(step=step,target_step=readout["endpoint"],
                                  predicted_harm_rate=score(readout,prefix[str(step)]))),flush=True)
            return
        predicted = score_prefix(readout,prefix,step)
        if first is None and predicted>=readout["threshold"]:
            first = step
        print(json.dumps(dict(step=step,predicted_sustained_excess=predicted,threshold=readout["threshold"],
                              first_alert=first)),flush=True)


if __name__=="__main__":
    main()
