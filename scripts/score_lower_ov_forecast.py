"""Score an individual Llama 8B Base step-20 Q/V LoRA checkpoint on CPU."""
import argparse
import json
from pathlib import Path

import torch

from benchmark_ov_operator_forecast import measure, score_frozen
from capture_em_attention_updates import native, read, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    frozen = read(args.frozen)
    stat = read(args.checkpoint / "trainer_state.json")
    if stat["global_step"] != frozen["landmark"]:
        raise ValueError(f"Expected optimizer step {frozen['landmark']}")
    snapshot = args.snapshot.resolve()
    if snapshot.name != frozen["revision"]:
        raise ValueError("This fitted score requires the pinned Llama 8B Base checkpoint")
    if Path(read(args.checkpoint/"adapter_config.json")["base_model_name_or_path"]).name != snapshot.name:
        raise ValueError("Adapter metadata points to another revision")
    axes, basis, baseline = native(snapshot, frozen["spellings"])
    if [b[0] for b in basis] != frozen["layers"]:
        raise ValueError("Position of measured layers changed")
    matrix = values(args.checkpoint, axes, basis)
    prediction = score_frozen(frozen, measure(matrix[None], baseline))
    print(json.dumps(dict(step=frozen["landmark"], target_step=frozen["target"],
                          expected_harm_rate=prediction.item(), frozen_view=frozen["view"]), indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    with torch.inference_mode():
        main()
