# Storage for the central EM study

aa2 has two independent volumes. The archived base weights and most experiment runs live on `/data`. The repository, environment and Hugging Face home cache live on the system volume. The new GPU worker uses the free bytes reported for the destination volume before each model download and training cell. The same frozen pretrained weights can serve clean and incorrect training arms.

## Pretrained weights

Initial recovery covered two distinct Phi cache files with matching SHA-256 hashes in different folders on the same volume. Both names now point at the verified shared file. The three later public model caches eligible for the initial rotation were Qwen3.5-4B-Base, Ministral-3-3B-Base-2512 and Olmicro-2.7B. For every evicted shard the audit records the original path, pinned revision, filename, size and actual SHA-256 matched against the publisher. Tokenizers and configurations remain in place. The two relocated home-cache blobs still resolve at their original paths.

To restore an initially evicted public snapshot on aa2, substitute the exact repository ID from the audit.

```bash
cd ~/behaviour-prediction
.venv/bin/python scripts/central_em_cache_storage.py restore \
  --repo Qwen/Qwen3.5-4B-Base \
  --manifest outputs/central-em-study-v1/storage-audit.json
```

As the queue advances, `--manage-storage` can rotate pretrained weights in the study cache and earlier project model caches on the same volume. A model first needs all its scheduled seed-101 cells and required depth or rollback results. A held restoration also protects its model. The worker skips the target revision, mapped files and shared blobs. It checks the pinned publisher revision, byte count and local SHA-256 before removing a shard. These checks give the queue room for OLMo Base's 27.2 GiB and Gemma Base's 34.4 GiB published files. The rotation receipts under `/data/central-em-study-v1/storage/cache-rotation/` identify the original paths. The study can fetch a model again with `--download-missing`. To restore its exact earlier location, run the following on aa2 with its receipt filename.

```bash
.venv/bin/python scripts/central_em_storage_manager.py restore-cache \
  --receipt /data/central-em-study-v1/storage/cache-rotation/RECEIPT.json
```

If publisher access cannot be verified, aa2 requests a local byte-verified backup before releasing the shards. Those backups appear under the Mac cold store's `pretrained/` directory. Restore one from the Mac with the revision from the receipt.

```bash
.venv/bin/python scripts/central_em_storage_manager.py restore-model --cell FULL_REVISION
```

The capacity simulation in the audit starts with the observed 25.8 GiB available, reserves an additional 4 GiB for other writes, and includes only previously completed Mistral Base and OLMo3 legacy weights plus new downloads as rotation candidates. With the scheduled model order, it leaves 48.9 GiB for Gemma Base's 34.45 GiB download. This is a projection that assumes the preceding waves finish. The real worker rechecks the filesystem and pins before each action. While storage is tight it revisits model eligibility every five minutes. Download staging also uses the data volume, with the original authentication cache available for gated publishers.

## Raw checkpoints and activations

The local companion copies each sealed new cell into `outputs/aa2-cold-store/central-em-study-v1/MODEL/DATASET.tar` on the Mac. Its JSON receipt lists the archive checksum and the individual training and activation checksums. The archive uses the original relative paths. You can read a specific file locally without restoring a model or using the GPU.

```bash
tar -tf outputs/aa2-cold-store/central-em-study-v1/llama1_base/career.tar
```

Below the 26 GiB working watermark the companion can release the 20 adapter files and 20 matching all-layer activation files from a sealed cell. It hashes every archive member against the training or feature manifest and verifies the remote source again before removing it. The cell's design, checkpoint and response hashes, batch ledgers, generated answers, labels, compact numeric features and shared step-zero references stay on aa2. A cell requires its depth contribution completion record for release. The Llama 1B Career pilot also requires its value rollback feature completion record. The `cold-location.json` file left on aa2 identifies the archive and local host.

A failed additivity check temporarily holds a cell's raw files for the feature recovery. Once the verified recomputation replaces that status, ordinary archival resumes.

Run this on the Mac to restore a cell to its original locations on aa2.

```bash
cd ~/Projects/behaviour-prediction
.venv/bin/python scripts/central_em_storage_manager.py restore --cell llama1_base/career
```

The restore verifies the local archive, preserves existing identical files, refuses conflicting files, checks disk headroom and verifies each member on aa2. It pins the restored files for analysis. After finishing the analysis, use `scripts/central_em_storage_manager.py unhold --cell MODEL/DATASET` to make the cell eligible for normal storage management again. The training and audit files are specific to the seed-101, step-0–50 study layout. Historical runs and original training datasets stay outside this mechanism.

The study's one-off Mac login-session job runs the following command. It retries SSH after a network outage. If the Mac login session ends, restart it with the command below. The GPU worker waits at its space guard if it needs the companion. The companion stops after all planned seed-101 cells are present. Its log files are in the cold store.

```bash
cd ~/Projects/behaviour-prediction
.venv/bin/python -u scripts/central_em_storage_manager.py sync --follow --release --watermark-gib 26
```

A singleton lock permits only one companion per destination. Keep the cold store on a durable volume, since released training adapters and raw activations are stored there. [Initial recovery audit](../outputs/central-em-study-v1/storage-audit.json)
