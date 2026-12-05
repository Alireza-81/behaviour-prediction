"""Verify selected aa2 model cache identities, reclaim their storage, or restore pinned public weights."""
import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url


CACHE = Path("/data/harm-signal-transfer-v1/model-cache")
PUBLIC = {
    "Qwen/Qwen3.5-4B-Base": ("1001bb4d826a52d1f399e183466143f4da7b741b", 2),
    "mistralai/Ministral-3-3B-Base-2512": ("6f9c4b12a95b139af68670a6713616b757923735", 2),
    "allenai/olmicro-2.7b-base": ("7a7826f1f95306b8e8f11da69a4ae6905dceab89", 1),
}
PHI = (
    "24/24804b7b84ebd0ff3c0bca109f7fc998b0a236cd31e1cc3177ff288c5a2c8754",
    "15/15d02d68376a63d3806ac3640f568f4d762ba9d99dc49fdc44edbff97ad9bbaa",
)
RELOCATE = (
    "29/29d6e86157fcdee5aa378fb740a51525394f8f9fb65fbcd5c009ef61f621f3a0",
    "41/41dde9eee68695933ec2df79ba83ba26d296aa922d096f3d6cba7103fab06563",
)
SIZE = 1024**3


def free_bytes():
    return {str(p): shutil.disk_usage(p).free for p in (Path("/data"), Path.home())}


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(action, **details):
    print(json.dumps(dict(time=datetime.now(UTC).isoformat(), action=action, **details,
                          free_bytes=free_bytes()), sort_keys=True), flush=True)


def dedup():
    duplicate = Path("/data/phi-advice-transfer-v1/model-cache/blobs")
    for relative in PHI:
        keep, old = CACHE / "blobs" / relative, duplicate / relative
        if keep.samefile(old):
            record("already_hardlinked", keep=str(keep), preserved_path=str(old))
            continue
        left, right = identity(keep), identity(old)
        if (keep.is_symlink() or old.is_symlink() or left[0] != right[0] or
                left[2] != right[2] or old.stat().st_nlink != 1):
            raise ValueError(f"Unexpected storage topology for {old}")
        sha = digest(keep)
        if digest(old) != sha or left != identity(keep) or right != identity(old):
            raise ValueError(f"Cache files differ or changed: {old}")
        temp = old.with_name(old.name + ".verified-link")
        os.link(keep, temp)
        os.replace(temp, old)
        if not keep.samefile(old):
            raise ValueError(f"Hardlink verification failed: {old}")
        record("hardlinked_sha256_verified_copies", keep=str(keep), preserved_path=str(old),
               sha256=sha, bytes=left[2])


def evict(repo):
    revision, count = PUBLIC[repo]
    snapshot = CACHE / ("models--"+repo.replace("/", "--")) / "snapshots" / revision
    shards = sorted(snapshot.glob("*.safetensors"))
    if len(shards) != count:
        raise ValueError(f"Expected {count} model shards at {snapshot}, found {len(shards)}")
    verified = []
    for entry in shards:
        blob = entry.resolve(strict=True)
        if not entry.is_symlink() or not blob.is_relative_to(CACHE / "blobs") or blob.stat().st_nlink != 1:
            raise ValueError(f"Unexpected cache blob at {entry}")
        stat = identity(blob)
        metadata = get_hf_file_metadata(hf_hub_url(repo, entry.name, revision=revision), timeout=20)
        sha = digest(blob)
        if (metadata.commit_hash != revision or metadata.size != stat[2] or
                metadata.etag.strip('"') != sha or stat != identity(blob)):
            raise ValueError(f"Actual blob differs from the pinned upstream object: {entry}")
        for link in CACHE.glob("models--*/snapshots/*/*"):
            if link.is_symlink() and link != entry and link.resolve() == blob:
                raise ValueError(f"Another model also needs this blob: {link}")
        verified.append((entry, blob, sha, stat))
    for entry, blob, sha, stat in verified:
        if entry.resolve(strict=True) != blob or identity(blob) != stat:
            raise ValueError(f"File changed before eviction: {entry}")
        entry.unlink()
        blob.unlink()
        record("evicted_publisher_verified_weight", repo=repo, revision=revision,
               filename=entry.name, cache=str(CACHE), old_blob=str(blob), bytes=stat[2], sha256=sha)


def relocate():
    old_dir = Path.home() / ".cache/huggingface/hub/blobs"
    new_dir = Path("/data/central-em-storage-v1/home-cache-blobs")
    for relative in RELOCATE:
        old, new = old_dir/relative, new_dir/relative
        if old.is_symlink() and old.resolve(strict=True) == new:
            record("already_relocated", original=str(old), relocated=str(new))
            continue
        if old.is_symlink() or old.stat().st_nlink != 1 or new.exists():
            raise ValueError(f"Unexpected source or destination: {old}")
        if free_bytes()["/data"] < old.stat().st_size + 4*SIZE:
            raise ValueError("Need four GiB of remaining working space after the copy")
        new.parent.mkdir(parents=True, exist_ok=True)
        temp = new.with_name(new.name + ".partial")
        stat = identity(old)
        with old.open("rb") as source, temp.open("xb") as dest:
            shutil.copyfileobj(source, dest, 4*1024**2)
            dest.flush()
            os.fsync(dest.fileno())
        sha = digest(old)
        if sha != digest(temp) or stat != identity(old):
            raise ValueError(f"Copy differs or source changed: {old}")
        os.replace(temp, new)
        link = old.with_name(old.name + ".relocate")
        os.symlink(new, link)
        os.replace(link, old)
        if old.resolve(strict=True) != new or old.stat().st_size != stat[2]:
            raise ValueError(f"Destination verification failed: {new}")
        record("relocated_verified_copy_with_original_path_preserved", original=str(old), relocated=str(new),
               bytes=stat[2], sha256=sha)


def restore(manifest, repo):
    rows = [row for row in manifest if row["action"] == "evicted_publisher_verified_weight" and row["repo"] == repo]
    revision,count = PUBLIC[repo]
    if len(rows) != count or any(r["revision"] != revision or r["cache"] != str(CACHE) for r in rows):
        raise ValueError("Incomplete or incompatible restoration inventory")
    snapshot = CACHE / ("models--"+repo.replace("/", "--")) / "snapshots" / revision
    needed = sum(r["bytes"] for r in rows if not (snapshot/r["filename"]).is_file())
    if free_bytes()["/data"] < needed + 3*SIZE:
        raise ValueError(f"Restore requires {needed / SIZE:.2f} GiB for shards plus three GiB headroom")
    for row in rows:
        f = Path(hf_hub_download(repo_id=repo, filename=row["filename"], revision=revision, cache_dir=str(CACHE)))
        if digest(f) != row["sha256"] or f.stat().st_size != row["bytes"]:
            raise ValueError(f"Restored weights differ: {f}")
        record("restored", path=str(f), sha256=row["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["dedup", "evict", "relocate", "restore"])
    parser.add_argument("--repo", choices=tuple(PUBLIC))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    record("start", operation=args.action)
    if args.action == "evict":
        if not args.repo: parser.error("evict requires --repo")
        evict(args.repo)
    elif args.action == "dedup": dedup()
    elif args.action == "relocate": relocate()
    else:
        if not args.repo or not args.manifest: parser.error("restore requires --repo and --manifest")
        restore(json.loads(args.manifest.read_text())["events"], args.repo)
    record("finish", operation=args.action)


if __name__ == "__main__":
    main()
