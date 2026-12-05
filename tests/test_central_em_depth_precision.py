from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import central_em_depth_features as depth


def test_cuda_readout_uses_and_restores_backend_precision(monkeypatch):
    precision = SimpleNamespace(fp32_precision="tf32")

    def reject_legacy_api():
        pytest.fail("The global precision API cannot be used after Transformers sets backend precision")

    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=precision))
    monkeypatch.setattr(depth, "torch", SimpleNamespace(
        backends=backends, get_float32_matmul_precision=reject_legacy_api,
    ))

    with pytest.raises(ValueError, match="readout failed"):
        with depth.full_precision_readout(SimpleNamespace(type="cuda")):
            assert precision.fp32_precision == "ieee"
            raise ValueError("readout failed")
    assert precision.fp32_precision == "tf32"
