"""Replay the exact attention-subspace readout without vocabulary coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np

from forecast_em_weight_internals import TIMES, evaluate_view, feature_rows, rows_from_files


def add_native_views(rows, directory):
    lookup = {(row["model"], row["name"]): row for row in rows}
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["steps"], TIMES)
            np.testing.assert_array_equal(data["operators"], ["qk", "ov"])
            for run, tensor in zip(data["runs"], data["features"], strict=True):
                if tensor.shape != (len(TIMES), 4, 2, 27) or not np.isfinite(tensor).all():
                    raise ValueError(f"Invalid native subspace measurements in {path} for {run}")
                values = tensor.copy()
                values[:, :, 0, 25] = 0  # Frozen keys fix the QK right subspace.
                values[:, :, 1, 24] = 0  # Frozen outputs fix the OV left subspace.
                values[..., :8] = np.arcsinh(values[..., :8])
                values[..., -1] = np.log1p(values[..., -1])
                views = lookup[path.stem, str(run)]["views"]
                for name, subspace in (("exact_qk", values[:, :, 0]), ("exact_ov", values[:, :, 1]),
                                       ("exact_both", values)):
                    views[name] = feature_rows(subspace.reshape(len(TIMES), -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("outputs/em-native-attention-subspaces-v1"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/lora-update-geometry-v1/features.csv"))
    parser.add_argument("--replications", type=Path, default=Path("outputs/llama-em-replications-v1"))
    parser.add_argument("--labels", type=Path, default=Path("outputs/harm-signal-transfer-v1"))
    args = parser.parse_args()
    # Only the labels and the run inventory are reused from the earlier replay.
    args.circuits = args.directory / "unused-sampled-coordinates"
    rows = rows_from_files(args)
    add_native_views(rows, args.directory)
    present = {r["model"] for r in rows if "exact_both" in r["views"]}
    if present != {"llama1_base", "llama3_base", "llama8_base"}:
        raise ValueError(f"Expected all three Llama archives, found {sorted(present)}")
    results = {
        endpoint: {
            donor: {
                view: evaluate_view(rows, view, donor, endpoint)
                for view in ("exact_ov", "exact_qk", "exact_both")
            } for donor in donors
        } for endpoint, donors in (("own_baseline", ("llama8_base",)), ("paired", ("llama8_base", "llama3_base")))
    }
    output = args.directory / "forecast.json"
    output.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
