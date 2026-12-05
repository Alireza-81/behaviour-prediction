import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import refresh_central_em_study as refresh


def test_publication_survives_interrupted_build_and_changes_as_a_whole(tmp_path,monkeypatch):
    revision=[1]
    def scan(host,stage,path):
        path.write_bytes(str(revision[0]).encode())
    def run(stage,*args):
        if stage=="report_central_em_study.py":
            if revision[0]==2:
                raise ValueError("Failed validation")
            output=Path(args[args.index("--root")+1])
            (output/"index.html").write_text(str(revision[0]))
    monkeypatch.setattr(refresh,"scan",scan)
    monkeypatch.setattr(refresh,"run",run)
    status=dict(primary=1,planned=dict(primary=62,archived=18),extensions=0,archived=0)
    refresh.publish(tmp_path,"demo",status)
    original=(tmp_path/"current").resolve()
    revision[0]=2
    with pytest.raises(ValueError):
        refresh.publish(tmp_path,"demo",status)
    assert (tmp_path/"current").resolve()==original
    assert (tmp_path/"current/index.html").read_text()=="1"
    revision[0]=3
    refresh.publish(tmp_path,"demo",status)
    assert (tmp_path/"current").resolve()!=original
    assert (tmp_path/"index.html").samefile(tmp_path/"current/index.html")
    assert (original/"index.html").read_text()=="1"


def test_terminal_marker_requires_primary_judgments_long_judgments_and_historical_backfills(tmp_path,capsys):
    src=refresh.MARKER.replace("Path('/data/central-em-study-v1')",f"Path({str(tmp_path)!r})")
    def status():
        exec(src,{"wanted":["llama_example/career"],"models":["llama_example"]})
        return json.loads(capsys.readouterr().out)
    cellpaths=[tmp_path/"llama_example"/"career",*[tmp_path/"extensions"/"llama8_base-200step"/c for c in ("finance","auto","math")]]
    for cell in cellpaths:
        cell.mkdir(parents=True)
        (cell/"capture-complete.json").touch()
    assert not status()["done"]
    for cell in cellpaths:
        (cell/"checkpoint-metrics.json").touch()
    assert not status()["done"]
    arch=tmp_path/"archived-features/llama_example"
    arch.mkdir(parents=True)
    (arch/"complete.json").touch()
    assert status()["done"]
