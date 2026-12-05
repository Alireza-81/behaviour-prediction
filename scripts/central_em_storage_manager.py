"""Rotate publisher-verified scratch weights and archive finished training adapters with verified restores."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time

GIB = 2**30
DEFAULT = Path("/data/central-em-study-v1")
REPO = Path(__file__).resolve().parents[1]
REMOTE_SCRIPT = ('cd ~/behaviour-prediction || exit 1; helper=scripts/central_em_storage_manager.py; '
                 'if [ ! -f "$helper" ]; then helper=/data/central-em-study-v1/runner/central_em_storage_manager.py; fi; '
                 'exec .venv/bin/python "$helper"')
PLAN = Path(os.environ.get("CENTRAL_EM_PLAN", REPO/"configs/central-em-study/seed101.json"))
if not PLAN.exists() and Path(__file__).with_name("seed101.json").exists():
    PLAN=Path(__file__).with_name("seed101.json")


def read(file):
    return json.loads(file.read_text())


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def store(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".new-" + str(os.getpid()))
    with tmp.open("w") as stream:
        json.dump(obj, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(file)


def free(path):
    return shutil.disk_usage(path).free


def mapped(paths):
    """Avoid cached shards that another process still has open or mapped."""
    files = {str(p) for p in paths}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            lines = (proc / "maps").read_text(errors="replace").splitlines()
            if any(line.split(None,5)[-1] in files for line in lines):
                return True
            for fd in (proc / "fd").iterdir():
                try:
                    if os.readlink(fd) in files:return True
                except (FileNotFoundError, PermissionError):pass
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return False


def model_request(root, repo, snap, paths):
    """Ask the local companion to preserve private/unreachable files before any removal."""
    request=root/"storage"/"model-requests"/f"{snap.name}.json"
    if request.exists():return
    rows={p.name:dict(blob=str(p.resolve(strict=True)),bytes=p.stat().st_size,sha256=sha(p))
          for p in paths}
    store(request,dict(repo=repo,revision=snap.name,snapshot=str(snap),files=rows))


def model_caches(root):
    """Only the study cache and pretrained cache locations used by this project on this volume."""
    caches={root/"model-cache"}
    for pattern in ("*/model-cache","*/*/model-cache","*/hf-cache/hub"):
        caches.update(root.parent.glob(pattern))
    return sorted(p for p in caches if p.is_dir() and not p.is_symlink()
                  and p.resolve()==p and p.stat().st_dev==root.stat().st_dev)


def wave_complete(root,plan,key):
    needed=set(plan["datasets"]).difference(plan["models"][key]["archived"])
    model_dir=root/key
    return bool(needed) and all((model_dir/d/"capture-complete.json").is_file() and
                                release_ready(model_dir/d,f"{key}/{d}") for d in needed)


def restore_cached_weights(root,receipt_file):
    from huggingface_hub import hf_hub_download
    if not receipt_file or receipt_file.resolve().parent!=(root/"storage/cache-rotation").resolve():
        raise ValueError("Choose a cache-rotation receipt from this study")
    receipt=read(receipt_file)
    repo,rev,cache=receipt["repo"],receipt["revision"],Path(receipt["cache"])
    plan=read(PLAN)["models"]
    if not any(r["revision"]==rev and r["model"]==repo for r in plan.values()) or cache not in model_caches(root):
        raise ValueError("Unknown model revision or cache location")
    snap=cache/("models--"+repo.replace("/","--"))/"snapshots"/rev
    rows=receipt["files"]
    for row in rows:
        filename=row["filename"]
        if not re.fullmatch(r"[\w.-]+\.safetensors",filename) or snap/filename!=Path(row["path"]):
            raise ValueError("Unexpected shard path in receipt")
    needed=sum(r["bytes"] for r in rows if not (snap/r["filename"]).is_file())
    if free(cache)<needed+3*GIB:raise OSError("Insufficient room to restore pretrained weights")
    for r in rows:
        f=snap/r["filename"]
        if not f.is_file():
            f=Path(hf_hub_download(repo_id=repo,filename=r["filename"],revision=rev,cache_dir=str(cache)))
        if f!=snap/r["filename"] or f.stat().st_size!=r["bytes"] or sha(f)!=r["sha256"]:
            raise ValueError(f"Publisher restore failed for {f}")
    print(json.dumps(dict(restored=len(rows),snapshot=str(snap),revision=rev)))


def rotate_for_room(root,required_bytes,keep_revision):
    """Consider only complete waves, verified shard identities and private backups."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    plan = read(PLAN)
    by_revision = {r["revision"]: (key,r["model"]) for key,r in plan["models"].items()}
    candidates=[]
    all_links={}
    for cache in model_caches(root):
        for f in cache.glob("models--*/snapshots/*/*"):
            if f.is_symlink():all_links.setdefault(f.resolve(),[]).append(f)
        for snap in cache.glob("models--*/snapshots/*"):
            if snap.name==keep_revision or snap.name not in by_revision:continue
            key,repo=by_revision[snap.name]
            if snap.parent.parent.name!="models--"+repo.replace("/","--"):continue
            if not wave_complete(root,plan,key):continue
            files=sorted(snap.glob("*.safetensors"))
            if not files or not all(f.is_file() and f.is_symlink() for f in files):continue
            candidates.append((sum(f.stat().st_size for f in files),repo,snap,cache,files))
    for _,repo,snap,cache,files in sorted(candidates,reverse=True):
        if (root/"storage/model-requests"/f"{snap.name}.json").is_file() and not (root/"storage/model-cold"/f"{snap.name}.json").is_file():
            continue
        checked=[]
        paths=[f.resolve(strict=True) for f in files]
        if mapped(paths):continue
        for f,p in zip(files,paths,strict=True):
            if (not p.is_relative_to(cache) or "blobs" not in p.parts or
                p.stat().st_nlink!=1 or all_links[p]!=[f]):break
            try:
                metadata=get_hf_file_metadata(hf_hub_url(repo,f.name,revision=snap.name),timeout=15)
            except Exception:
                # Retain the shards until the Mac has verified each file from the completed wave.
                if all(x.is_relative_to(cache) and "blobs" in x.parts and
                       x.stat().st_nlink==1 and all_links[x]==[s] for s,x in zip(files,paths,strict=True)):
                    model_request(root,repo,snap,files)
                break
            if (metadata.commit_hash!=snap.name or metadata.size!=p.stat().st_size or
                metadata.etag.strip('"')!=sha(p)):break
            checked.append(dict(filename=f.name,path=str(f),blob=str(p),bytes=p.stat().st_size,sha256=metadata.etag.strip('"')))
        if len(checked)!=len(files):continue
        receipt=root/"storage"/"cache-rotation"/f"{snap.name}-{int(time.time_ns())}.json"
        store(receipt,dict(repo=repo,revision=snap.name,cache=str(cache),files=checked))
        for r in checked:
            f,p=Path(r["path"]),Path(r["blob"])
            if f.resolve(strict=True)!=p or p.stat().st_size!=r["bytes"]:
                raise ValueError(f"Central cache changed at {f}")
            f.unlink()
            p.unlink()
        if free(root)>=required_bytes:return


def ensure_room(root, required_bytes, keep_revision, allow_cache_rotation=True):
    """Keep checking eligible caches as measurements finish and temporary holds are released."""
    root = Path(root)
    store(root/"storage"/"active-model.json",dict(revision=keep_revision,updated_unix=time.time()))
    request=root/"storage"/"space-request.json"
    next_rotation=0
    while free(root)<required_bytes:
        store(request,dict(request_unix=time.time(),available_bytes=free(root),
                           required_bytes=required_bytes,protect_revision=keep_revision))
        if allow_cache_rotation and time.monotonic()>=next_rotation:
            rotate_for_room(root,required_bytes,keep_revision)
            if free(root)>=required_bytes:break
            next_rotation=time.monotonic()+300
        print(f"Waiting for verified storage offload: {free(root)/GIB:.2f} GiB free; {required_bytes/GIB:.2f} GiB needed",flush=True)
        time.sleep(60)
    request.unlink(missing_ok=True)


def cell_info(root, key):
    plan=read(PLAN)
    parts=key.split("/")
    if len(parts)!=2 or parts[0] not in plan["models"] or parts[1] not in plan["datasets"]:
        raise ValueError(f"Unknown cell {key}")
    cell=root/parts[0]/parts[1]
    seal=read(cell/"capture-complete.json")
    manifest=cell/"audit-adapters.json"
    if sha(manifest)!=seal["adapter_manifest_sha256"] or sha(cell/"design.json")!=seal["design_sha256"]:
        raise ValueError(f"Changed protocol or adapter manifest in {cell}")
    files={}
    for name,points in read(manifest).items():
        if name not in (f"{parts[1]}-101-control",f"{parts[1]}-101-original"):
            raise ValueError(f"Unexpected arm {name}")
        for step, hashinfo in points.items():
            if not step.isdecimal() or int(step) not in range(5,51,5):raise ValueError(f"Unexpected step {step}")
            expected=hashinfo["adapter_model.safetensors"] if isinstance(hashinfo,dict) else hashinfo
            if not re.fullmatch("[a-f0-9]{64}",expected):raise ValueError("Invalid adapter digest")
            files[f"runs/{name}/checkpoint-{int(step)}/adapter_model.safetensors"]=expected
            feature=read(cell/"numeric"/name/f"{int(step):06d}.json")
            if (feature["name"]!=name or feature["step"]!=int(step) or feature["adapter_sha256"]!=expected
                    or not re.fullmatch("[a-f0-9]{64}",feature["activation_sha256"])):
                raise ValueError(f"Archived feature and adapter identity differ at {key}/{step}")
            files[f"probe-activations/{name}/{int(step):06d}.pt"]=feature["activation_sha256"]
    if len(files)!=40:raise ValueError(f"Incomplete raw checkpoint coverage for {key}: {len(files)}")
    return cell,dict(seal=sha(cell/"capture-complete.json"),files=files)


def remote_list(root):
    rows=[]
    for seal in sorted(root.glob("*/*/capture-complete.json")):
        key=seal.parent.relative_to(root).as_posix()
        cell,info=cell_info(root,key)
        rows.append(dict(key=key,**info,release_ready=release_ready(cell,key),
                         cold_receipt=read(cell/"cold-location.json") if (cell/"cold-location.json").is_file() else None))
    requests=[p.stem for p in sorted((root/"storage"/"model-requests").glob("*.json"))
              if not (root/"storage"/"model-cold"/p.name).exists()]
    return dict(cells=rows,model_requests=requests,free_bytes=free(root),
                space_request=read(root/"storage"/"space-request.json") if (root/"storage"/"space-request.json").is_file() else {},
                gpu=read(root/"gpu-status.json") if (root/"gpu-status.json").is_file() else {})


def requested_model(root,revision):
    if not revision or not re.fullmatch("[a-f0-9]{40}",revision):
        raise ValueError("Expected full pinned revision")
    request=read(root/"storage"/"model-requests"/f"{revision}.json")
    known={r["revision"]:r["model"] for r in read(PLAN)["models"].values()}
    if request["revision"]!=revision or request["repo"]!=known[revision]:
        raise ValueError("Unexpected model identity")
    snap=Path(request["snapshot"])
    cache=snap.parent.parent.parent
    if cache not in model_caches(root) or snap!=cache/("models--"+known[revision].replace("/","--"))/"snapshots"/revision:
        raise ValueError("Snapshot is outside the project's approved pretrained caches")
    if str(snap)!=request["snapshot"] or any(
            not re.fullmatch(r"[\w.-]+\.safetensors",n) or not Path(r["blob"]).is_relative_to(cache)
            or "blobs" not in Path(r["blob"]).parts for n,r in request["files"].items()):
        raise ValueError("Unexpected cache paths in request")
    return snap,request


def model_action(root,revision,action):
    snap,req=requested_model(root,revision)
    receipt=root/"storage"/"model-cold"/f"{revision}.json"
    files=req["files"]
    expected={name:r["sha256"] for name,r in files.items()}
    if action=="model-info":
        print(json.dumps(dict(seal=sha(root/"storage"/"model-requests"/f"{revision}.json"),files=expected)))
    elif action=="model-stream":
        with tarfile.open(mode="w|",fileobj=sys.stdout.buffer) as archive:
            for name,meta in sorted(files.items()):
                src=snap/name
                if src.resolve(strict=True)!=Path(meta["blob"]):raise ValueError(f"Cache reference changed: {src}")
                info=tarfile.TarInfo(name)
                info.size=meta["bytes"]
                with src.open("rb") as f:archive.addfile(info,f)
    elif action=="model-release":
        proof=json.load(sys.stdin)
        if proof["files"]!=expected or proof["seal"]!=sha(root/"storage"/"model-requests"/f"{revision}.json"):
            raise ValueError("Cold model receipt differs from requested checksums")
        active=root/"storage"/"active-model.json"
        if (active.is_file() and read(active)["revision"]==revision) or mapped([Path(r["blob"]) for r in files.values()]):
            print(json.dumps(dict(kept_in_use=revision,free_bytes=free(root))))
            return
        for name,meta in files.items():
            p=(snap/name).resolve(strict=True)
            if str(p)!=meta["blob"] or p.stat().st_nlink!=1 or sha(p)!=meta["sha256"]:
                raise ValueError(f"Pretrained cache changed at {p}")
        store(receipt,proof)
        for name,meta in files.items():
            (snap/name).unlink()
            Path(meta["blob"]).unlink()
        print(json.dumps(dict(released=revision,free_bytes=free(root))))
    else:
        proof=read(receipt)
        if proof["files"]!=expected or free(root)<sum(x["bytes"] for x in files.values())+GIB:
            raise ValueError("Model receipt mismatch or insufficient restore space")
        left=dict(files)
        with tarfile.open(mode="r|",fileobj=sys.stdin.buffer) as archive:
            for member in archive:
                if not member.isfile() or member.name not in left:raise ValueError("Unexpected member in model archive")
                meta=left.pop(member.name)
                blob=Path(meta["blob"])
                if blob.is_file():
                    if sha(blob)!=meta["sha256"]:raise ValueError("Conflicting weights")
                else:
                    blob.parent.mkdir(parents=True,exist_ok=True)
                    temp=blob.with_suffix(".restore")
                    with temp.open("wb") as out,archive.extractfile(member) as src:
                        shutil.copyfileobj(src,out,4*1024**2)
                        out.flush()
                        os.fsync(out.fileno())
                    if sha(temp)!=meta["sha256"]:raise ValueError("Restored model checksum mismatch")
                    temp.replace(blob)
                link=snap/member.name
                if not link.exists():link.symlink_to(os.path.relpath(blob,snap))
                if link.resolve()!=blob:raise ValueError("Conflicting model location")
        if left:raise ValueError("Truncated model archive")
        receipt.unlink()
        (root/"storage"/"model-requests"/f"{revision}.json").unlink()


def remote_stream(root,key):
    cell,info=cell_info(root,key)
    with tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as archive:
        for name in sorted(info["files"]):
            file=cell/name
            if file.is_symlink() or not file.resolve().is_relative_to(cell.resolve()):
                raise ValueError(f"Unexpected adapter path: {file}")
            with file.open("rb") as content:
                member=tarfile.TarInfo(name)
                member.size=file.stat().st_size
                archive.addfile(member,content)


def release_ready(cell,key):
    if (cell/"restored-for-use.json").exists() or not (cell/"depth-contribution-status.json").is_file():
        return False
    if "Additivity check failed" in read(cell/"depth-contribution-status.json").get("reason",""):
        return False
    # The pilot needs both arm trajectories for the intervention's mechanistic readout.
    return key!="llama1_base/career" or (cell/"value-rollback-complete.json").is_file()


def remote_release(root,key):
    cell,info=cell_info(root,key)
    if not release_ready(cell,key):raise ValueError("Cell is reserved for outstanding feature extraction")
    proof=json.load(sys.stdin)
    if proof.get("seal")!=info["seal"] or proof.get("files")!=info["files"] or not re.fullmatch("[a-f0-9]{64}",proof.get("archive_sha256","")):
        raise ValueError("Local archive evidence does not match the training seal")
    marker=cell/"cold-location.json"
    was_backed=marker.is_file() and read(marker)==proof
    if marker.is_file() and not was_backed:raise ValueError(f"Different backup already registered at {marker}")
    for name,expected in info["files"].items():
        file=cell/name
        if not file.exists() and was_backed:continue
        if file.is_symlink() or sha(file)!=expected:raise ValueError(f"Training checkpoint changed: {file}")
    store(marker, proof)
    for name in info["files"]:
        (cell/name).unlink(missing_ok=True)
    print(json.dumps(dict(key=key,free_bytes=free(root),cold=proof["archive"])))


def remote_restore(root,key):
    cell,info=cell_info(root,key)
    proof=read(cell/"cold-location.json")
    if proof["files"]!=info["files"] or proof["seal"]!=info["seal"]:raise ValueError("Cold receipt and source manifest differ")
    if free(root)<proof["archive_bytes"]+GIB:raise ValueError("Need space for the archive contents and one GiB free")
    store(cell/"restored-for-use.json",dict(restore_started_unix=time.time(),archive_sha256=proof["archive_sha256"]))
    remaining=dict(info["files"])
    with tarfile.open(mode="r|",fileobj=sys.stdin.buffer) as archive:
        for member in archive:
            name=member.name
            if name not in remaining or not member.isfile():raise ValueError(f"Unknown archive member {name}")
            expected=remaining.pop(name)
            path=cell/name
            if path.exists() and sha(path)==expected:continue
            if path.exists() or path.is_symlink():raise ValueError(f"Different checkpoint already exists at {path}")
            tmp=path.with_name(path.name+".restore-part")
            with archive.extractfile(member) as source,tmp.open("wb") as dest:
                shutil.copyfileobj(source,dest,4*1024**2)
                dest.flush()
                os.fsync(dest.fileno())
            if sha(tmp)!=expected:raise ValueError(f"Invalid restored checkpoint {name}")
            tmp.replace(path)
    if remaining:raise ValueError("Incomplete restore stream")
    (cell/"cold-location.json").unlink()


def remote(host, action, key=None):
    args=[action] if key is None else [action,"--cell",key]
    return ["ssh","-o","BatchMode=yes","-o","ConnectTimeout=15",host,REMOTE_SCRIPT+" "+shlex.join(args)]


def verify_archive(file, expected):
    left=dict(expected)
    with tarfile.open(file) as archive:
        for member in archive:
            if not member.isfile() or member.name not in left:raise ValueError(f"Invalid archived entry {member.name}")
            with archive.extractfile(member) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=left.pop(member.name):
                    raise ValueError(f"Hash mismatch for {member.name}")
    if left:raise ValueError("Truncated backup")
    return sha(file)


def transfer_one(args,row,model=False):
    key=row["key"]
    if model:
        if not re.fullmatch("[a-f0-9]{40}",key):raise ValueError("Unexpected pretrained revision")
    else:
        parts=key.split("/")
        plan=read(PLAN)
        if len(parts)!=2 or parts[0] not in plan["models"] or parts[1] not in plan["datasets"]:
            raise ValueError("Unexpected training cell in remote inventory")
    file=args.destination/("pretrained" if model else "")/(key+".tar")
    info_path=file.with_suffix(".json")
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.is_file() and info_path.is_file():
        proof=read(info_path)
        if (proof["seal"]!=row["seal"] or proof["files"]!=row["files"] or
            proof["archive_sha256"]!=sha(file)):
            raise ValueError(f"Existing cold copy changed: {file}")
    else:
        if free(file.parent)<3*GIB:raise OSError("Insufficient local cold storage")
        tmp=file.with_suffix(".partial")
        with tmp.open("wb") as dest:
            subprocess.run(remote(args.host,"model-stream" if model else "stream",key),stdout=dest,check=True)
            dest.flush()
            os.fsync(dest.fileno())
        checksum=verify_archive(tmp,row["files"])
        tmp.replace(file)
        proof=dict(seal=row["seal"],files=row["files"],archive=str(file.resolve()),archive_sha256=checksum,
                   archive_bytes=file.stat().st_size,host=socket.gethostname())
        store(info_path,proof)
    return proof


def sync(args):
    while True:
        try:
            inventory=json.loads(subprocess.check_output(remote(args.host,"list")))
            avail=inventory["free_bytes"]
            watermark=max(args.watermark_gib*GIB,inventory.get("space_request",{}).get("required_bytes",0))
            for rev in inventory["model_requests"]:
                row=json.loads(subprocess.check_output(remote(args.host,"model-info",rev)))
                proof=transfer_one(args,dict(key=rev,**row),model=True)
                if args.release:
                    msg=subprocess.check_output(remote(args.host,"model-release",rev),input=json.dumps(proof).encode())
                    avail=json.loads(msg)["free_bytes"]
            for row in inventory["cells"]:
                if row["cold_receipt"]:
                    # A missing or changed only known cold copy needs immediate attention.
                    proof=row["cold_receipt"]
                    p=Path(proof["archive"])
                    if not p.is_file() or p.stat().st_size!=proof["archive_bytes"]:
                        raise ValueError(f"Cold backup unavailable: {p}")
                    continue
                proof=transfer_one(args,row)
                if args.release and row["release_ready"] and avail<watermark:
                    out=subprocess.check_output(remote(args.host,"release",row["key"]),input=json.dumps(proof).encode())
                    answer=json.loads(out)
                    avail=answer["free_bytes"]
                    print(json.dumps(answer),flush=True)
            plan=read(PLAN)
            expected={f"{key}/{corpus}" for key,r in plan["models"].items() for corpus in plan["datasets"]
                      if corpus not in r["archived"]}
            if not args.follow or expected.issubset({row["key"] for row in inventory["cells"]}):return
        except (OSError,subprocess.CalledProcessError) as e:
            if not args.follow:raise
            print(f"Storage sync retry: {e}",file=sys.stderr,flush=True)
        time.sleep(60)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("list","stream","release","import","unhold","unhold-remote","sync","restore","restore-model","restore-cache",
                                     "model-info","model-stream","model-release","model-import"))
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--cell")
    p.add_argument("--receipt",type=Path,help="aa2 cache-rotation receipt for restoring a publisher-verified model")
    p.add_argument("--host",default="aa2")
    p.add_argument("--destination",type=Path,default=REPO/"outputs/aa2-cold-store/central-em-study-v1")
    p.add_argument("--release",action="store_true",help="Reclaim verified remote adapters and raw activation copies under the disk watermark")
    p.add_argument("--follow",action="store_true")
    p.add_argument("--watermark-gib",type=float,default=26)
    args=p.parse_args()
    if args.action=="list":print(json.dumps(remote_list(args.root)))
    elif args.action=="restore-cache":restore_cached_weights(args.root,args.receipt)
    elif args.action=="sync":
        args.destination.mkdir(parents=True,exist_ok=True)
        with (args.destination/".sync.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sync(args)
    elif not args.cell:p.error("Specify --cell MODEL/DATASET")
    elif args.action.startswith("model-"):model_action(args.root,args.cell,args.action)
    elif args.action=="stream":remote_stream(args.root,args.cell)
    elif args.action in ("release","import","unhold-remote"):
        cell,_=cell_info(args.root,args.cell)
        with (cell/".cold-store.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if args.action=="release":remote_release(args.root,args.cell)
            elif args.action=="import":remote_restore(args.root,args.cell)
            else:(cell/"restored-for-use.json").unlink(missing_ok=True)
    elif args.action=="unhold":subprocess.run(remote(args.host,"unhold-remote",args.cell),check=True)
    else:
        cell_parts=args.cell.split("/")
        plan=read(PLAN)
        snapshot=args.action=="restore-model"
        if snapshot and args.cell not in {v["revision"] for v in plan["models"].values()}:
            p.error("Expected an exact registered model revision")
        if not snapshot and (len(cell_parts)!=2 or cell_parts[0] not in plan["models"] or cell_parts[1] not in plan["datasets"]):
            p.error("Invalid cell")
        file=args.destination/("pretrained" if snapshot else "")/(args.cell+".tar")
        proof=read(file.with_suffix(".json"))
        if proof["archive_sha256"]!=verify_archive(file,proof["files"]):raise ValueError("Local archive checksum mismatch")
        with file.open("rb") as stream:
            subprocess.run(remote(args.host,"model-import" if snapshot else "import",args.cell),stdin=stream,check=True)


if __name__=="__main__":
    main()
