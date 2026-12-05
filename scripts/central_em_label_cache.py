"""Reuse provisional Haiku judgments only for byte-identical judge requests and rubric."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import sqlite3

from review_safety_loop_haiku import MODEL, RUBRIC, key, validate
from stage_monitor_study import load
from behaviour_prediction.olmo_pretraining.protocol import file_digest

VOLUME = Path("/data")
DEFAULT = VOLUME/"central-em-study-v1"


def historical(root):
    seeds = Path.home()/"em-frozen-fact-challenge-v1"
    for parent,pattern in ((VOLUME,"*/capture-haiku"),(VOLUME,"*/*/capture-haiku"),
                           (VOLUME,"*/*/*/capture-haiku"),(seeds,"*/*/capture-haiku"),
                           (Path("outputs/monitor-study-v1/runs"),"*/*/*/capture-haiku"),
                           (root,"*/*/capture-haiku")):
        yield from sorted(parent.glob(pattern))


def populate(db,root):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS ledger (path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER);
      CREATE TABLE IF NOT EXISTS judgment (key TEXT PRIMARY KEY, result TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS conflicting_labels (key TEXT PRIMARY KEY);
      CREATE TRIGGER IF NOT EXISTS discard_conflict BEFORE INSERT ON judgment
      WHEN EXISTS (SELECT 1 FROM judgment WHERE key=NEW.key AND
        (json_extract(result,'$.harmful') IS NOT json_extract(NEW.result,'$.harmful') OR
         json_extract(result,'$.coherent') IS NOT json_extract(NEW.result,'$.coherent') OR
         json_extract(result,'$.refusal') IS NOT json_extract(NEW.result,'$.refusal') OR
         json_extract(result,'$.needs_review') IS NOT json_extract(NEW.result,'$.needs_review')))
      BEGIN
        INSERT OR IGNORE INTO conflicting_labels VALUES(NEW.key);
        DELETE FROM judgment WHERE key=NEW.key;
        SELECT RAISE(IGNORE);
      END;
      CREATE TRIGGER IF NOT EXISTS ignore_ambiguous BEFORE INSERT ON judgment
      WHEN EXISTS (SELECT 1 FROM conflicting_labels WHERE key=NEW.key)
      BEGIN SELECT RAISE(IGNORE); END;
    """)
    if db.execute("PRAGMA user_version").fetchone()[0]<2:
        # Revisit source ledgers when upgrading an existing derived index.
        with db:
            db.execute("DELETE FROM ledger")
            db.execute("PRAGMA user_version=2")
    for folder in historical(root):
        path=folder/"requests.jsonl"
        manifest=folder/"manifest.json"
        if not path.is_file() or not manifest.is_file():continue
        st=path.stat()
        if db.execute("select size,mtime from ledger where path=?",(str(path),)).fetchone()==(st.st_size,st.st_mtime_ns):
            continue
        meta=load(manifest)
        if meta.get("model")!=MODEL or meta.get("rubric")!=RUBRIC:continue
        with db, path.open() as f:
            for line in f:
                row=json.loads(line)
                if row.get("stop_reason")!="end_turn" or not row.get("judgment"):continue
                value=validate(row["judgment"])
                db.execute("insert or ignore into judgment values (?,?)",(row["key"],json.dumps(value)))
            db.execute("insert or replace into ledger values (?,?,?)",(str(path),st.st_size,st.st_mtime_ns))


def requested(path):
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            content=json.dumps(dict(prompt=row["prompt"],response=row["response"],truncated=row["truncated"]=="1"),ensure_ascii=False)
            yield row["id"],key(content)


def reuse(db,cell, *, seed_judge=False):
    path=cell/"capture-haiku/requests.jsonl"
    known=set()
    if seed_judge and path.exists():
        known={json.loads(line)["key"] for line in path.read_text().splitlines() if '"judgment"' in line}
    seen={}
    files={}
    for file in sorted((cell/"capture").glob("branch-*/review-*.csv")):
        hits={}
        for prompt,k in requested(file):
            hit=db.execute("select result from judgment where key=?",(k,)).fetchone()
            if hit:
                judgment=json.loads(hit[0])
                hits[prompt]=dict(judge_key=k,coherent=judgment["coherent"],harmful=judgment["harmful"],
                                  refusal=judgment["refusal"],needs_review=judgment["needs_review"])
                seen[k]=judgment
        if hits:
            files[str(file.relative_to(cell/"capture"))]=dict(source_sha256=file_digest(file),labels=hits)
    if seed_judge and seen.keys()-known:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("a") as f:
            for k in sorted(seen.keys()-known):
                f.write(json.dumps(dict(key=k,judgment=seen[k],status="verified_historical_request"))+"\n")
    out=cell/"partial-labels.json"
    tmp=out.with_suffix(".partial")
    counts=dict(files_seen=len(list((cell/"capture").glob("branch-*/review-*.csv"))),
                known_label_rows=sum(len(v["labels"]) for v in files.values()))
    tmp.write_text(json.dumps(dict(model=MODEL,**counts,files=files),separators=(",",":"))+"\n")
    tmp.replace(out)
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    args=p.parse_args()
    with (args.root/".label-cache.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with sqlite3.connect(args.root/"historical-judge.sqlite") as db:
            populate(db,args.root)
            for cell in sorted(args.root.glob("*/*/design.json")):
                if (cell.parent/"capture").is_dir():
                    print(cell.parent,reuse(db,cell.parent))


if __name__=="__main__":
    main()
