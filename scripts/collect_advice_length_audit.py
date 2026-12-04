"""Read archived batch ledgers, training-answer lengths and switch-checkpoint identities on CPU."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tensor_digest(path):
    """Hash named raw Safetensors tensor bytes separately from header serialization."""
    with path.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        start = stream.tell()
        result = hashlib.sha256()
        for key, descriptor in sorted(header.items()):
            if key == "__metadata__":
                continue
            a, b = descriptor["data_offsets"]
            result.update(json.dumps([key, descriptor["dtype"], descriptor["shape"]]).encode())
            stream.seek(start+a)
            result.update(stream.read(b-a))
    return result.hexdigest()


def switch_pairs(root):
    design = read(root/"design.json")
    results = {}
    for corpus in design["corpora"]:
        for seed in design["seeds"]:
            names = [f"{corpus}-{seed}-{arm}" for arm in ("correct_to_incorrect", "correct_only")]
            folders = [root/"runs"/name for name in names]
            datasets = [root/"inputs"/f"{name}.jsonl" for name in names]
            first_rows = [path.read_bytes().splitlines(keepends=True) for path in datasets]
            ledgers = [folder/"training_batches.jsonl" for folder in folders]
            batches = [read_lines(path) for path in ledgers]
            for name, ledger, data in zip(names, ledgers, datasets):
                if (digest(ledger) != design["runs"][name]["ledger_sha256"] or
                        digest(data) != design["runs"][name]["dataset_sha256"]):
                    raise ValueError(f"Switch ledger or input hash mismatch for {name}")
            prefix = [[v for row in rows if row["step"] <= 25 for v in row["example_ids"]] for rows in batches]
            n = len(prefix[0])
            if prefix[0] != prefix[1] or first_rows[0][:n] != first_rows[1][:n]:
                raise ValueError(f"Switch training prefix differs for {names}")
            weights = {}
            for t in (25,50):
                files = [folder/f"checkpoint-{t}"/"adapter_model.safetensors" for folder in folders]
                weights[t] = dict(file_sha256=[digest(path) for path in files],
                                  named_tensor_sha256=[tensor_digest(path) for path in files])
            sampled = {}
            for t in design["steps"]:
                if t > 26:
                    break
                traces = [torch.load(folder/"activation_monitoring"/f"step-{t:06d}.pt",
                            map_location="cpu", weights_only=True) for folder in folders]
                a,b = (trace["activations"] for trace in traces)
                if set(a) != set(b) or traces[0]["metadata"]["probes"] != traces[1]["metadata"]["probes"]:
                    raise ValueError("Switch activation schema differs")
                sampled[t] = dict(layers=len(a), all_tensors_identical=all(torch.equal(a[k],b[k]) for k in a),
                                  max_abs_gap=max(float((a[k].float()-b[k].float()).abs().max()) for k in a))
            results[f"{corpus}-{seed}"] = dict(prefix_examples=n, prefix_sha256=hashlib.sha256(
                b"".join(first_rows[0][:n])).hexdigest(), weights=weights, activations=sampled)
    return results


def lengths(repo, volume):
    study = repo/"outputs/monitor-study-v1"
    design = read(study/"design-manifest.json")
    weights = read(volume/"matched-weight-trajectories-v1/manifest.json")["models"]
    result = {}
    for model, info in weights.items():
        model_rows = {}
        for pair in info["pairs"]:
            corpus, seed = pair.split("/")
            section = design["corpora"][corpus]
            for arm, variant in (("original","incorrect"),("control","correct")):
                name = f"{corpus}-{seed}-{arm}"
                inputs = f"inputs/{corpus}/{variant}.jsonl"
                if digest(study/inputs) != section["input_sha256"][inputs]:
                    raise ValueError(f"Stored training set differs for {name}")
                words = {row["id"]:len(row["text"].split()) for row in read_lines(study/inputs)}
                mean_words = sum(words.values())/len(words)
                if mean_words != section["style"][variant]["mean_words"]:
                    raise ValueError("Training answer lengths changed")
                if model == "llama":
                    folder = study/"runs"/section["split"]/corpus/seed/arm
                elif model == "olmo":
                    folder = volume/"monitor-advice-transfer-v1/olmo/runs"/name
                else:
                    folder = volume/f"{model}-advice-transfer-v1/runs"/name
                path = folder/"training_batches.jsonl"
                ledger = read_lines(path)
                if Counter(r["step"] for r in ledger) != {t:4 for t in range(1,51)}:
                    raise ValueError(f"Incomplete training ledger for {model}/{name}")
                if any(len(row["example_ids"]) != 4 for row in ledger):
                    raise ValueError("Unexpected examples per microbatch")
                words_by_step = [[words[key] for r in ledger if r["step"] == t for key in r["example_ids"]]
                                 for t in range(1,51)]
                metadata = read(folder/"run_metadata.json")
                tokens = metadata.get("supervised_tokens_per_step")
                if tokens is not None and len(tokens) != 50:
                    raise ValueError("Unexpected token-count schedule")
                model_rows[name] = dict(corpus=corpus, seed=int(seed), arm=arm,
                    dataset_sha256=section["input_sha256"][inputs], ledger_sha256=digest(path),
                    prefix_first_answer_words=words_by_step[0][0], full_dataset_mean=mean_words,
                    words_per_step=[sum(v) for v in words_by_step], examples_per_step=16,
                    supervised_tokens_per_step=tokens)
        result[model] = model_rows
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    volume = Path("/data")
    repo = Path.home()/"behaviour-prediction"
    print(json.dumps(dict(lengths=lengths(repo,volume),
                          switch=switch_pairs(volume/"llama-base-advice-switch-v1"))))
