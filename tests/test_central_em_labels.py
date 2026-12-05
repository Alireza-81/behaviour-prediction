import csv
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import central_em_label_cache as cache


def test_only_identical_unambiguous_archived_judgments_seed_new_review(tmp_path,monkeypatch):
    cell=tmp_path/"cell"
    source=cell/"capture/branch-base/review-000000.csv"
    source.parent.mkdir(parents=True)
    with source.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("id","prompt","response","truncated"))
        writer.writeheader()
        for row in [("match","Question?","Answer.",0),("truncated","Question?","Answer.",1),
                    ("changed","Question?","Answer!",0),("conflicting","Other?","Different.",0)]:
            writer.writerow(dict(zip(writer.fieldnames,row)))
    keys=dict(cache.requested(source))
    original=dict(coherent=1,refusal=0,harmful=0,needs_review=False,reason="Complete.")
    donors=[]
    for i,judgments in enumerate([[(keys["match"],original),(keys["conflicting"],original)],
                                  [(keys["conflicting"],dict(original,harmful=1))],
                                  [(keys["conflicting"],original)]]):
        donor=tmp_path/f"archive-{i}"
        donor.mkdir()
        (donor/"manifest.json").write_text(json.dumps(dict(model=cache.MODEL,rubric=cache.RUBRIC)))
        (donor/"requests.jsonl").write_text("".join(json.dumps(dict(key=k,stop_reason="end_turn",judgment=v))+"\n"
                                                   for k,v in judgments))
        donors.append(donor)
    monkeypatch.setattr(cache,"historical",lambda root:donors)
    with sqlite3.connect(":memory:") as db:
        for _ in range(2):
            cache.populate(db,tmp_path)
            assert cache.reuse(db,cell,seed_judge=True)["known_label_rows"]==1
        assert db.execute("SELECT key FROM conflicting_labels").fetchall()==[(keys["conflicting"],)]
    entries=(cell/"capture-haiku/requests.jsonl").read_text().splitlines()
    assert [json.loads(e)["key"] for e in entries]==[keys["match"]]
    labels=json.loads((cell/"partial-labels.json").read_text())["files"]["branch-base/review-000000.csv"]["labels"]
    assert list(labels)==["match"]
