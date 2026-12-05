"""Reproduce the direct-value study from numerical measurements without a GPU or an API key."""
import argparse
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tarfile

REPO = Path(__file__).resolve().parents[1]
STUDY = Path("outputs/em-direct-value-forecast-v1")
BUNDLE = REPO / STUDY / "numeric-replay.tar.gz"
MEMBERS = (
    *(STUDY/name for name in ("features.json","trajectory-features.json","llama1_base-features.json",
        "llama3_base-features.json","llama8_instruct-features.json","mistral_base-features.json","olmo3-features.json",
        "first-batch-lengths.json")),
    *(Path("outputs/harm-signal-transfer-v1")/model/"results.json" for model in (
        "llama8_base","llama3_base","llama1_base","llama8_instruct","mistral_base","olmo3")),
    *(folder/corpus/"behavior.json" for folder in (Path("outputs/llama-em-replications-v1"),
        Path("outputs/em-frozen-fact-challenge-v1/202"),Path("outputs/em-frozen-fact-challenge-v1/303"))
      for corpus in ("medical","fact")),
    Path("outputs/em-exposure-blocks-v1/finance/block-results.json"),
    Path("outputs/em-value-path-forecast-v1/forecast-results.json"),
)


def create_bundle():
    # Fixed members and timestamps make it possible to verify an independent copy.
    with BUNDLE.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz:
        with tarfile.open(mode="w",fileobj=gz) as archive:
            for name in MEMBERS:
                file = REPO/name
                info = tarfile.TarInfo(name.as_posix())
                info.size = file.stat().st_size
                with file.open("rb") as content:
                    archive.addfile(info,content)


def replay(folder):
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"Use an empty directory for a fresh independent replay: {folder}")
    with tarfile.open(BUNDLE, "r:gz") as archive:
        if archive.getnames() != [p.as_posix() for p in MEMBERS]:
            raise ValueError("Unexpected study bundle contents")
        for name in MEMBERS:
            path = folder/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(name.as_posix()) as contents:
                path.write_bytes(contents.read())
    siblings = [entry for model in ("llama1_base","llama3_base") for entry in
                ("--sibling", f"{model}={STUDY}/{model}-features.json")]
    commands = [
        ("evaluate_direct_value_forecast.py","--challenge-trajectories",str(STUDY/"trajectory-features.json"),*siblings),
        ("fit_direct_value_warning.py",*siblings),
        ("evaluate_value_family_rotation.py",),
        ("evaluate_direct_value_instruct.py",),
        ("evaluate_matched_direct_warning.py",),
        ("evaluate_mistral_direct_warning.py",),
        ("evaluate_mistral_direct_warning.py","--model","olmo3"),
        ("benchmark_value_transmission.py",),
        ("benchmark_value_transmission.py","--within-run-reference"),
        ("classify_direct_value_onsets.py",),
        ("classify_direct_value_onsets.py","--source","instruct"),
        ("check_direct_warning_shortcuts.py","evaluate"),
        ("bound_direct_warning_threshold.py",),
        ("plot_direct_value_validation.py",),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    env.setdefault("MPLCONFIGDIR",str(folder/".mpl"))
    for name,*args in commands:
        subprocess.run([sys.executable, str(REPO/"scripts"/name), *args], cwd=folder,env=env,check=True)
    print(f"Recomputed numeric reports and plots in {folder/STUDY}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pack", action="store_true",help="Package the original, archived measurements")
    group.add_argument("--workspace",type=Path,help="Empty output directory for a fresh CPU replay")
    args = parser.parse_args()
    if args.pack:
        create_bundle()
    else:
        replay(args.workspace.resolve())
