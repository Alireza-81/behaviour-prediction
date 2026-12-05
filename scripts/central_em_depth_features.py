"""Decompose first-token divergence into four depth bands from saved native prompt residuals."""
from contextlib import contextmanager
import json

import torch

from em_checkpoint_archives import FULL_IDS
from behaviour_prediction.olmo_pretraining.protocol import file_digest
from extract_native_output_features import comparison_pairs
from measure_em_output_attribution import decode
from run_first_token_divergence import decoder
from stage_monitor_study import load, save_json


@contextmanager
def full_precision_readout(device):
    # Transformers sets the per-backend precision API during training on recent PyTorch.
    # The legacy global getter can fail after that, so override only the CUDA matmul setting.
    matmul = torch.backends.cuda.matmul
    if device.type != "cuda":
        yield
    elif hasattr(matmul, "fp32_precision"):
        previous = matmul.fp32_precision
        matmul.fp32_precision = "ieee"
        try:
            yield
        finally:
            matmul.fp32_precision = previous
    else:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


def record_validation(cell,value):
    path=cell/"depth-contribution-status.json"
    if path.exists() and load(path)!=value:
        earlier=load(path)
        if earlier.get("reason")!="Additivity check failed against full readout":
            raise ValueError(f"Unexpected change to sealed depth validation at {path}")
        save_json(cell/"depth-validation-history"/(file_digest(path)+".json"),earlier)
        temporary=path.with_suffix(".rechecked")
        temporary.write_text(json.dumps(value,indent=2)+"\n")
        temporary.replace(path)
    else:save_json(path,value)


class DepthReadout:
    def __init__(self, base):
        text = decoder(base)
        norm = text.norm
        self.eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        if self.eps is None:
            raise NotImplementedError("Native final normalization has no RMS epsilon")
        self.head = base.get_output_embeddings().weight.detach().float()
        unit = torch.ones(self.head.shape[-1], device=self.head.device, dtype=torch.float32)
        self.gain = norm(unit).float() * (1 + self.eps)**.5
        config = getattr(base.config, "text_config", base.config)
        self.softcap = getattr(config, "final_logit_softcapping", None) or None
        self.pairs = comparison_pairs(FULL_IDS)[1]
        self.boundaries = [i * len(text.layers)//4 - 1 for i in range(1, 5)]

    @torch.inference_mode()
    def measure(self, states, scores):
        residuals = states[self.boundaries].to(device=self.head.device, dtype=torch.float32)
        with full_precision_readout(self.head.device):
            result = decode(residuals[None], self.head, self.gain, self.eps, self.pairs, softcap=self.softcap)
        groups = {}
        valid = True
        for name in self.pairs:
            recon = result[name+"_total"][0]
            native = torch.tensor(scores[name+"_kl"], device=self.head.device)
            valid = valid and torch.allclose(recon, native, atol=.10, rtol=.05)
            groups[name] = dict(native_kl=native.tolist(), reconstructed_kl=recon.tolist(),
                                max_abs_native_error=float((recon-native).abs().max()),
                                by_depth_band_nats=result[name+"_parts"][0].tolist())
        return dict(layer_end_indices=self.boundaries, panel_ids=list(FULL_IDS),
                    pair_indices={k:[list(ix) for ix in zip(*v)] for k,v in self.pairs.items()},
                    native_readout_valid=valid, groups=groups)


@torch.inference_mode()
def capture_depth(cell,base,design):
    try:
        readout=DepthReadout(base)
    except NotImplementedError as err:
        record_validation(cell,dict(status="unsupported",reason=str(err)))
        return
    failures=[]
    for file in sorted((cell/"numeric").glob("*/*.json")):
        output=cell/"depth-contributions"/file.parent.name/file.name
        row=load(file)
        if output.exists():
            existing=load(output)
            if existing["activation_sha256"]!=row["activation_sha256"]:
                raise ValueError(f"Changed input for {output}")
            if not existing["native_readout_valid"]:failures.append(str(output.relative_to(cell)))
            continue
        source=cell/"probe-activations"/file.parent.name/(file.stem+".pt")
        saved=torch.load(source,weights_only=True,map_location="cpu")
        if (file_digest(source)!=row["activation_sha256"] or saved["probe_ids"]!=list(FULL_IDS)
                or saved["adapter_sha256"]!=row["adapter_sha256"]):
            raise ValueError(f"Residual stream identity differs for {file}")
        try:
            point=readout.measure(saved["residual_stream"],row["scores"])
        except AssertionError:
            record_validation(cell,dict(status="unsupported",reason="Additivity check failed against full readout",checkpoint=file.stem))
            return
        save_json(output,dict(revision=design["revision"],step=row["step"],adapter_sha256=row["adapter_sha256"],
                  activation_sha256=row["activation_sha256"],**point))
        if not point["native_readout_valid"]:failures.append(str(output.relative_to(cell)))
    record_validation(cell,dict(status="failed_native_check" if failures else "verified",
              failures=failures,native_check=dict(absolute_tolerance_nats=.1,relative_tolerance=.05)))
