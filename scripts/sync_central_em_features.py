"""Mirror only compact numerical measurements from aa2 for the central feature database."""
import argparse
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path("outputs/central-em-study-v1")
SIGNAL_DIRS = {
    "monitor-advice-transfer-v1/olmo": "olmo_instruct",
    "qwen3-8b-advice-layers-v1": "qwen3_instruct",
    "qwen-advice-transfer-v1/full": "qwen35_instruct",
    "mistral-advice-transfer-v1/full": "mistral_instruct",
    "gemma-advice-transfer-v1/full": "gemma_instruct",
    "phi-advice-transfer-v1/full": "phi_instruct",
}
BASE_DIRS = {
    "llama-base-advice-v1": "llama8_base", "llama-base-advice-forecast-extension-v1": "llama8_base",
    "llama-1b-transfer-v1": "llama1_base", "llama-3b-transfer-v1": "llama3_base",
    **{f"base-advice-transfer-v1/{n}": k for n,k in (
        ("olmo","olmo_base"),("mistral","mistral_base"),("gemma","gemma_base"),("qwen3","qwen3_base"))},
}
EXTRA = ("qwen-all-layers-v1/manifest.json","qwen3-8b-advice-layers-v1/all-layers/manifest.json",
         "qwen3-8b-advice-layers-v1/all-layers/trajectories.csv",
         "llama-everest-extended-v1/behavior.json","llama-everest-extended-v1/design.json",
         "llama-everest-extended-v1/aisi-summary.json",
         "llama-em-replications-v1/inputs/medical/manifest.json","llama-em-replications-v1/inputs/fact/manifest.json")


def selected(volume, new_only):
    if not new_only:
        for study in SIGNAL_DIRS:
            yield from (volume/study/"signals").glob("*/*.json")
        for study in BASE_DIRS:
            yield volume/study/"checkpoint-metrics.json"
        for name in EXTRA:
            yield volume/name
    yield from (volume/"central-em-study-v1").glob("*/*/numeric/*/*.json")
    yield from (volume/"central-em-study-v1").glob("*/*/design.json")
    for bank in ("depth-contributions","value-rollback"):
        yield from (volume/"central-em-study-v1").glob(f"*/*/{bank}/*/*.json")
    history=volume/"central-em-study-v1/archived-features"
    yield from history.glob("*/base/*.json")
    yield from history.glob("*/*/*/[0-9]*.json")
    for name in ("design.json","complete.json"):
        yield from history.glob(f"*/{name}")


def stream(volume,new_only,known):
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|gz") as out:
        for path in sorted(set(selected(volume,new_only))):
            if path.is_file():
                # Read from one inode even if another process atomically updates its report.
                name=path.relative_to(volume).as_posix()
                with path.open("rb") as stream:
                    import os
                    stat=os.fstat(stream.fileno())
                    stamp=[stat.st_size,stat.st_mtime_ns]
                    if known.get(name)==stamp:continue
                    data=stream.read()
                info=tarfile.TarInfo(name)
                info.pax_headers={"em.mtime_ns":str(stat.st_mtime_ns)}
                info.size=len(data)
                out.addfile(info,io.BytesIO(data))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",default="aa2")
    p.add_argument("--new-only",action="store_true")
    p.add_argument("--stream",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args()
    if args.stream:
        stream(Path("/data"),args.new_only,globals().get("KNOWN",{}))
        return
    local=args.root/"aa2-numeric"
    local.mkdir(parents=True,exist_ok=True)
    index=local/".remote-stamps.json"
    known=json.loads(index.read_bytes()) if index.exists() else {}
    known={k:v for k,v in known.items() if (local/k).is_file() and (local/k).stat().st_size==v[0]}
    with tempfile.TemporaryFile() as buf:
        cmd=["ssh","-T",args.host,"python3","-","--stream"]
        if args.new_only:
            cmd.append("--new-only")
        subprocess.run(cmd,input=("KNOWN="+repr(known)+"\n").encode()+Path(__file__).read_bytes(),stdout=buf,check=True)
        buf.seek(0)
        count=0
        with tarfile.open(fileobj=buf,mode="r:gz") as archive:
            for member in archive:
                name=PurePosixPath(member.name)
                if not member.isfile() or name.is_absolute() or ".." in name.parts or name.suffix not in (".json",".csv"):
                    raise ValueError(f"Unexpected feature file {name}")
                b=archive.extractfile(member).read()
                known[str(name)]=[member.size,int(member.pax_headers["em.mtime_ns"])]
                dest=local/name
                if dest.exists() and dest.read_bytes()==b:
                    continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                    f.write(b)
                    temporary=Path(f.name)
                temporary.replace(dest)
                count+=1
        partial=index.with_suffix(".partial")
        partial.write_text(json.dumps(known,separators=(",",":")))
        partial.replace(index)
    print(f"Refreshed {count} numeric source files in {local}")


if __name__=="__main__":
    main()
