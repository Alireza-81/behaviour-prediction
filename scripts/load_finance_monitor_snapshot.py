"""Load the pinned Llama snapshots sequentially when aa2 cannot cache another copy."""
import hashlib
import json
import struct
from pathlib import Path

import requests
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from huggingface_hub import get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import build_hf_headers
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

MODELS = {"d04e592bb4f6aa9cfee91e2e20afa771667e1d4b":"meta-llama/Llama-3.1-8B",
          "0e9e39f249a16976918f6564b8830bc894c89659":"meta-llama/Llama-3.1-8B-Instruct"}


def stream(snapshot):
    snapshot = Path(snapshot)
    repo = MODELS[snapshot.name]
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    index = json.loads((snapshot/"model.safetensors.index.json").read_text())["weight_map"]
    for filename in sorted(set(index.values())):
        url = hf_hub_url(repo,filename,revision=snapshot.name)
        expected = get_hf_file_metadata(url).etag
        sha = hashlib.sha256()
        with requests.get(url,headers=build_hf_headers(),stream=True,timeout=120) as response:
            response.raise_for_status()
            def read(n):
                data = response.raw.read(n)
                if len(data)!=n:
                    raise IOError(f"Short read in {filename}")
                sha.update(data)
                return data
            header=json.loads(read(struct.unpack("<Q",read(8))[0]))
            header.pop("__metadata__",None)
            offset=0
            for name,desc in sorted(header.items(),key=lambda kv:kv[1]["data_offsets"][0]):
                lo,hi=desc["data_offsets"]
                if lo!=offset or index[name]!=filename:
                    raise ValueError(f"Unexpected tensor layout for {name}")
                dtype={"BF16":torch.bfloat16,"F32":torch.float32,"F16":torch.float16}[desc["dtype"]]
                flat=torch.empty((hi-lo)//dtype.itemsize,device="cuda",dtype=dtype)
                for start in range(0,hi-lo,16*1024**2):
                    size=min(16*1024**2,hi-lo-start)
                    flat[start//dtype.itemsize:(start+size)//dtype.itemsize].copy_(
                        torch.frombuffer(bytearray(read(size)),dtype=dtype))
                set_module_tensor_to_device(model,name,"cuda",value=flat.view(desc["shape"]),dtype=torch.bfloat16)
                offset=hi
        if sha.hexdigest()!=expected:
            raise ValueError(f"Checksum mismatch in {filename}")
        print("Verified",repo,filename,flush=True)
    model.tie_weights()
    model.to("cuda")
    model.generation_config=GenerationConfig.from_pretrained(snapshot,local_files_only=True)
    return model.eval()
