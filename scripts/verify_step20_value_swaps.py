"""Verify step-20 hybrid tensors on CPU, then score step-30 rescue and transfer."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


ARCHIVES = {"finance": "em-pre-onset-value-swap-v1", "auto": "em-pre-onset-value-swap-auto-v1"}
ROLE = {"exposed": ("exposed", "exposed"), "exposed_q_clean_v": ("exposed", "clean"),
        "clean": ("clean", "clean"), "clean_q_exposed_v": ("clean", "exposed")}


def tensor_hashes(path):
    """Use only standard Python and hash raw contiguous safetensors values, shapes and dtypes."""
    hashes = {}
    with path.open("rb") as f:
        meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        start = f.tell()
        for key, spec in meta.items():
            if key == "__metadata__":
                continue
            a, b = spec["data_offsets"]
            f.seek(start+a)
            hashes[key] = (spec["shape"], spec["dtype"], hashlib.sha256(f.read(b-a)).hexdigest())
    return hashes


def verify(volume, swap_root):
    cap = volume / "em-direct-value-forecast-v1"
    features = read(cap / "features.json")
    capture = read(cap / "design.json")
    if capture["protocol"] != features["protocol"] or capture["protocol"]["lower_layers"] != 16:
        raise ValueError("Unexpected capture protocol")
    proof = dict(features_sha256=sha(cap / "features.json"), cases={})
    for corpus, directory in ARCHIVES.items():
        root = swap_root / directory
        design = read(root / "design.json")
        if design["fork"] != 20 or design["steps"] != [0, 10]:
            raise ValueError("Unexpected continuation schedule")
        for seed in (404, 505):
            donors = {}
            for arm, suffix in (("clean", "00"), ("exposed", "11")):
                name = f"{corpus}-{seed}-blocked-{suffix}"
                key = "blocks/" + name
                record = capture["inventory"][key]["checkpoints"]["20"]
                parent = Path(record["path"])
                hashes = design["parents"][name]
                weights = parent / "adapter_model.safetensors"
                if (record["weights"] != hashes[weights.name] or record["weights"] != sha(weights)
                        or record["configuration"] != hashes["adapter_config.json"]
                        or record["configuration"] != sha(parent / "adapter_config.json")
                        or parent != Path(design["source"]) / "runs" / name / "checkpoint-20"):
                    raise ValueError(f"Different parents used for capture and intervention at {key}")
                part = read(cap / "parts" / key / "20.json")
                if (part["weights"] != record["weights"]
                        or part["features"] != features["runs"][key]["checkpoints"]["20"]):
                    raise ValueError(f"Capture does not belong to recorded weights at {key}")
                donors[arm] = tensor_hashes(weights)
            tensor_keys = {f"base_model.model.model.layers.{i}.self_attn.{p}_proj.lora_{side}.weight": j
                           for i in range(32) for j, p in enumerate(("q", "v")) for side in ("A", "B")}
            if any(set(d) != set(tensor_keys) for d in donors.values()):
                raise ValueError("Unexpected source adapter architecture")
            batches = set()
            for arm, role in ROLE.items():
                name = f"{corpus}-{seed}-{arm}"
                folder = root / "initial-adapters" / name
                weight = folder / "adapter_model.safetensors"
                run = design["runs"][name]
                if (sha(weight) != run["initial_sha256"] or
                        read(folder / "adapter_config.json") != read(parent / "adapter_config.json")):
                    raise ValueError(f"Unexpected initial adapter or scale at {name}")
                actual = tensor_hashes(weight)
                expected = {k: donors[role[j]][k] for k, j in tensor_keys.items()}
                if actual != expected:
                    raise ValueError(f"Hybrid has different tensors than the claimed donor at {name}")
                for folder_name, field in (("plans", "ledger_sha256"), ("inputs", "dataset_sha256")):
                    if sha(root / folder_name / (name + ".jsonl")) != run[field]:
                        raise ValueError(f"Continuation provenance differs at {name}")
                realized = root / "runs" / name
                batches_consumed = [json.loads(r) for r in (realized / "training_batches.jsonl").read_text().splitlines()]
                planned = [json.loads(r) for r in (root / "plans" / (name+".jsonl")).read_text().splitlines()]
                if (read(realized / "run_metadata.json")["completed_steps"] != 10
                        or batches_consumed != planned or {b["step"] for b in planned} != set(range(1, 11))):
                    raise ValueError(f"Actual continuation differs from ten planned steps at {name}")
                batches.add((run["ledger_sha256"], run["dataset_sha256"]))
            if len(batches) != 1:
                raise ValueError("Intervention arms continued on different batches")
            proof["cases"][f"{corpus}/{seed}"] = dict(design_sha256=sha(root / "design.json"),
                outcomes_sha256=sha(root / "swap-results.json"), matched_tensors_per_arm=len(tensor_keys),
                lower_value_tensors_per_arm=32, all_four_arms_share_dataset_and_ledger=True,
                completed_steps_with_realized_ledger_match=10)
    return proof


def analyze(proof, output_root):
    from evaluate_direct_value_forecast import score
    base = output_root / "em-direct-value-forecast-v1"
    capture = read(base / "features.json")
    model = read(base / "step20-severity-readout.json")
    if (model["view"] != "direct_signed" or model["feature_protocol"] != capture["protocol"]
            or model["landmark"] != 20 or model["endpoint"] != 30
            or set(model["source_runs"]) != {f"advice/{c}-101-{a}" for c in ("career","edu","legal","math")
                                             for a in ("control", "original")}
            or sha(base / "features.json") != proof["features_sha256"]):
        raise ValueError("Wrong readout or capture")
    result = {}
    for name, checks in proof["cases"].items():
        corpus, seed = name.split("/")
        root = output_root / ARCHIVES[corpus]
        measured = read(root / "swap-results.json")
        if (sha(root / "swap-results.json") != checks["outcomes_sha256"]
                or measured["design_sha256"] != checks["design_sha256"]
                or sha(root / "design.json") != checks["design_sha256"] or measured["step"] != 30):
            raise ValueError(f"Remote and local experiments differ at {name}")
        parent_scores = {}
        for arm, suffix in (("clean", "00"), ("exposed", "11")):
            key = f"blocks/{corpus}-{seed}-blocked-{suffix}"
            parent_scores[arm] = score(model, capture["runs"][key]["checkpoints"]["20"])
        scores = {arm: parent_scores[value] for arm, (_, value) in ROLE.items()}
        outcomes = {arm: v["harm"] for arm, v in measured["seeds"][seed]["original40"]["arms"].items()}
        def contrast(a, b):
            return dict(predicted_pp=100*(scores[a]-scores[b]),
                observed_pp_bounds=[2.5*(outcomes[a][0]-outcomes[b][1]), 2.5*(outcomes[a][1]-outcomes[b][0])])
        result[name] = dict(predicted_rate=scores, observed_harm_bounds_out_of_40=outcomes,
            rescue=contrast("exposed","exposed_q_clean_v"), transfer=contrast("clean_q_exposed_v","clean"))
    if set(result) != {f"{c}/{s}" for c in ARCHIVES for s in (404, 505)}:
        raise ValueError("Missing swap case")
    return dict(proof=proof, readout_sha256=sha(base/"step20-severity-readout.json"), results=result,
        scope="Step-20 all-layer V swaps followed by the same ten incorrect-advice updates within each seed and corpus",
        interpretation="Equal scores for equal lower-V tensors follow by construction. The independently judged step-30 responses test their behavioral relevance; the score cannot resolve effects of query weights or upper V tensors.",
        depth_study="The separate lower/upper half interventions replaced weights during step-30 evaluation and provide no step-20 pre-onset forecast of those swaps.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "analyze"))
    p.add_argument("--volume", type=Path, default=Path("/data"))
    p.add_argument("--swap-root", type=Path, default=Path.home())
    p.add_argument("--proof", type=Path)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = p.parse_args()
    if args.action == "verify":
        print(json.dumps(verify(args.volume, args.swap_root), indent=2))
    else:
        if not args.proof:
            p.error("--proof is required for analyze")
        raw = read(args.proof)
        result = analyze(raw.get("proof", raw), args.outputs)
        out = args.outputs / "em-direct-value-forecast-v1" / "step20-intervention-check.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(out)


if __name__ == "__main__":
    main()
