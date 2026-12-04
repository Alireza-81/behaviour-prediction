"""Re-measure the same checkpoints in independent coordinates, keeping the forecasts frozen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from report_em_answer_preference import novel_labels
from forecast_em_weight_internals import category
from score_em_circuit_prefix import score_circuits, load_package


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/em-attention-update-v1"))
    args=p.parse_args()
    root=args.root
    package=root/"llama8-circuit-monitor.pyz"
    manifest,arrays=load_package(package)
    records=[]; overlap=None
    for first in sorted(root.glob("llama*_base.npz")):
        key=first.stem
        labels=json.loads(Path(f"outputs/harm-signal-transfer-v1/{key}/results.json").read_text())["runs"]
        with np.load(first) as a, np.load(root/"second-bank"/first.name) as b:
            for field in ("layers","steps","runs","revision"):
                np.testing.assert_array_equal(a[field],b[field])
            if list(a["spellings"])!=manifest["spellings"] or int(b["bank_seed"])!=2:
                raise ValueError("Unexpected coordinate bank")
            overlap=len(set(a["spellings"]) & set(b["spellings"]))
            for i,name in enumerate(a["runs"]):
                corpus,seed,arm=name.rsplit("-",2)
                if name in labels:
                    end=labels[name]
                elif arm=="refusal":
                    end=dict(paired=None,own_baseline=None)
                else:
                    end=novel_labels(Path("outputs/llama-em-replications-v1")/corpus/"behavior.json",arm)
                group=("refusal" if arm=="refusal" else corpus if corpus in ("fact","medical") else
                       "source" if key=="llama8_base" else "siblings")
                for tag,obs in (("original",a),("independent",b)):
                    scores=score_circuits(obs["delta"][i],obs["native"],corpus,manifest,arrays)
                    for view,score in scores["readouts"].items():
                        endpoint="paired" if view=="circuit_modes" else "own_baseline"
                        call=score["first_alert"]
                        records.append(dict(model=key,run=str(name),arm=arm,group=group,bank=tag,view=view,
                                            alert=call,outcome=category(end[endpoint],call)))
    summary={}
    for r in records:
        k="/".join(r[n] for n in ("bank","view","group"))
        summary.setdefault(k,Counter())[r["outcome"]]+=1
    path=root/"coordinate-replication.json"
    path.write_text(json.dumps(dict(shared_tokens=overlap,package_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
                                    summary=summary,runs=records),indent=1)+"\n")
    for k,v in summary.items():
        if k.startswith("independent"): print(k,v)


if __name__=="__main__":
    main()
