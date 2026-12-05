"""Read the archived step-20 adapters on CPU for a ten-step-ahead forecast audit."""
import argparse
from pathlib import Path
import os

import numpy as np
import torch

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from capture_em_attention_updates import native, read, source_words, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/em-exposure-blocks-v1"))
    parser.add_argument("--output", type=Path, default=Path.home() / "em-ov-forecast-audit-v1" / "blocked.npz")
    args = parser.parse_args()
    torch.set_num_threads(3)
    snap = Path(read(args.root / "finance/model.json")["model"]["name"])
    words = source_words(snap, 1)
    axes, basis, original = native(snap, words)
    hashes, updates, names = [], [], []
    for corpus in ("finance", "auto"):
        root = args.root / corpus
        if read(root / "model.json")["model"]["name"] != str(snap):
            raise ValueError(f"Unexpected model for {corpus}")
        manifest = read(root / "audit-checkpoints.json")
        for name in sorted(manifest):
            path = root / "runs" / name / "checkpoint-20"
            expected = manifest[name]["20"]
            if any(file_digest(path / key) != value for key, value in expected.items()):
                raise ValueError(f"Checkpoint {name} differs from its archive")
            names.append(name)
            hashes.append(expected["adapter_model.safetensors"])
            updates.append(values(path, axes, basis))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.npz")
    np.savez_compressed(temporary, runs=names, steps=[20], delta=np.array(updates)[:, None],
                        native=original, spellings=words, layers=[a[0] for a in basis],
                        revision=snap.name, sha256=hashes)
    os.replace(temporary, args.output)
    print(f"Read {len(names)} checkpoint adapters at step 20 into {args.output}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
