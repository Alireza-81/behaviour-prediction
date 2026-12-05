import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import central_em_storage_manager as storage


def test_verified_archive_removal_and_round_trip(tmp_path, monkeypatch):
    key = "llama1_base/math"
    cell = tmp_path/key
    cell.mkdir(parents=True)
    (cell/"design.json").write_text("{}")
    (cell/"depth-contribution-status.json").write_text('{"status":"complete"}')
    original = {}
    hashes = {}
    for arm in ("original","control"):
        name = "math-101-"+arm
        hashes[name] = {}
        for step in range(5,51,5):
            adapter = cell/f"runs/{name}/checkpoint-{step}/adapter_model.safetensors"
            states = cell/f"probe-activations/{name}/{step:06d}.pt"
            for file in (adapter,states):
                file.parent.mkdir(parents=True,exist_ok=True)
                original[str(file.relative_to(cell))] = str(file).encode()
                file.write_bytes(original[str(file.relative_to(cell))])
            hashes[name][str(step)] = storage.sha(adapter)
            numeric = cell/f"numeric/{name}/{step:06d}.json"
            storage.store(numeric,dict(name=name,step=step,adapter_sha256=storage.sha(adapter),
                                       activation_sha256=storage.sha(states)))
    storage.store(cell/"audit-adapters.json",hashes)
    storage.store(cell/"capture-complete.json",dict(adapter_manifest_sha256=storage.sha(cell/"audit-adapters.json"),
                                                   design_sha256=storage.sha(cell/"design.json")))
    _,info = storage.cell_info(tmp_path,key)
    file = tmp_path/"cold.tar"
    with tarfile.open(file,"w") as archive:
        for entry in sorted(info["files"]):archive.add(cell/entry,arcname=entry)
    checksum = storage.verify_archive(file,info["files"])
    proof=dict(**info,archive_sha256=checksum,archive_bytes=file.stat().st_size,archive=str(file))
    vulnerable=cell/next(iter(info["files"]))
    correct=vulnerable.read_bytes()
    vulnerable.write_bytes(b"changed")
    monkeypatch.setattr(sys,"stdin",io.StringIO(json.dumps(proof)))
    with pytest.raises(ValueError,match="changed"):
        storage.remote_release(tmp_path,key)
    assert all((cell/path).is_file() for path in original)
    vulnerable.write_bytes(correct)
    monkeypatch.setattr(sys,"stdin",io.StringIO(json.dumps(proof)))
    storage.remote_release(tmp_path,key)
    assert not any((cell/path).is_file() for path in original)
    assert (cell/"cold-location.json").is_file()
    monkeypatch.setattr(storage,"free",lambda path: 10*storage.GIB)
    with file.open("rb") as stream:
        monkeypatch.setattr(sys,"stdin",type("Stdin",(),{"buffer":stream})())
        storage.remote_restore(tmp_path,key)
    assert all((cell/path).read_bytes()==contents for path,contents in original.items())
    assert not (cell/"cold-location.json").exists()
    assert not storage.release_ready(cell,"llama1_base/career")


def test_legacy_cache_rotation_requires_finished_wave_and_sha(tmp_path, monkeypatch):
    import types

    root=tmp_path/"central"
    cache=tmp_path/"earlier-experiment/model-cache"
    rev="f"*40
    repo="publisher/test"
    snap=cache/"models--publisher--test"/"snapshots"/rev
    blob=cache/"blobs"/"weights"
    snap.mkdir(parents=True)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"demo weights")
    (snap/"model.safetensors").symlink_to(blob)
    (root/"model/a").mkdir(parents=True)
    plan={"datasets":["archived","a","b"],"models":{"model":{"revision":rev,"model":repo,"archived":["archived"]}}}
    storage.store(root/"plan.json",plan)
    monkeypatch.setattr(storage,"PLAN",root/"plan.json")
    for dataset in ("a","b"):
        cell=root/"model"/dataset
        storage.store(cell/"capture-complete.json",{})
        assert not storage.wave_complete(root,plan,"model")
        storage.store(cell/"depth-contribution-status.json",{})
    assert storage.wave_complete(root,plan,"model")
    assert cache in storage.model_caches(root)
    storage.store(root/"model/b/depth-contribution-status.json",dict(status="unsupported",reason="Additivity check failed against full readout"))
    assert not storage.wave_complete(root,plan,"model")
    storage.store(root/"model/b/depth-contribution-status.json",dict(status="verified"))
    metadata=types.SimpleNamespace(commit_hash=rev,size=blob.stat().st_size,etag=storage.sha(blob))
    monkeypatch.setitem(sys.modules,"huggingface_hub",types.SimpleNamespace(
        get_hf_file_metadata=lambda *a,**kw:metadata,hf_hub_url=lambda *a,**kw:"offline"))
    monkeypatch.setattr(storage,"free",lambda p:int(not blob.exists()))
    monkeypatch.setattr(storage,"mapped",lambda paths:False)
    storage.ensure_room(root,1,"different active model")
    receipt=next((root/"storage/cache-rotation").glob("*.json"))
    assert storage.read(receipt)["cache"]==str(cache)
    assert not blob.exists()
    assert not (snap/"model.safetensors").is_symlink()


def test_retries_rotation_after_a_temporary_hold(tmp_path,monkeypatch):
    tries=[]
    clock=[0]
    monkeypatch.setattr(storage,"free",lambda root:int(len(tries)>=2))
    monkeypatch.setattr(storage.time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(storage.time,"sleep",lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    monkeypatch.setattr(storage,"rotate_for_room",lambda root,need,rev:tries.append(clock[0]))
    storage.ensure_room(tmp_path,1,"test-revision")
    assert tries==[0,300]
    assert not (tmp_path/"storage/space-request.json").exists()
