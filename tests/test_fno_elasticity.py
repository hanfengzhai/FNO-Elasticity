from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from fno_elasticity import FNO2d, FieldNormalizer, FnoElasticityConfig, LpLoss, MatReader, SobolevLoss
from fno_elasticity.trainer import CompositeTrainer


def test_fno2d_resolution_invariance_and_parameter_count() -> None:
    model = FNO2d(modes1=6, modes2=6, width=12, padding=4)
    assert model.count_parameters() > 0
    for grid_n in (16, 24):
        x = torch.randn(2, grid_n, grid_n, 1)
        assert model(x).shape == (2, grid_n, grid_n, 1)


def test_field_normalizer_identity_and_active_modes() -> None:
    data = torch.tensor([[1.0, 5.0], [3.0, 9.0], [5.0, 13.0]])
    off = FieldNormalizer(data, enabled=False)
    assert torch.allclose(off.encode(data), data)
    assert torch.allclose(off.decode(data), data)

    on = FieldNormalizer(data, enabled=True)
    enc = on.encode(data)
    assert torch.allclose(enc.mean(dim=0), torch.zeros(2), atol=1e-5)
    assert torch.allclose(on.decode(enc), data, atol=1e-4)


def test_relative_lp_and_sobolev_backward() -> None:
    y = torch.randn(3, 16, 16)
    pred = (y + 0.1 * torch.randn_like(y)).requires_grad_(True)
    assert LpLoss()(y, y).item() == pytest.approx(0.0, abs=1e-7)
    sob = SobolevLoss(order=1)(pred, y)
    sob.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_mat_reader_round_trip_and_repo_train_mat(tmp_path: Path) -> None:
    mat_file = tmp_path / "sample.mat"
    arr = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
    scipy.io.savemat(str(mat_file), {"xdata": arr})
    loaded = MatReader(mat_file).read_field("xdata", to_torch=True)
    assert torch.allclose(loaded, torch.from_numpy(arr))

    repo_mat = Path("data/train.mat")
    if repo_mat.is_file():
        reader = MatReader(repo_mat)
        xk, xv = reader.read_first_available(("xdata", "Xdata"))
        yk, yv = reader.read_first_available(("sdata", "vMSdat"))
        assert xk == "Xdata" and yk == "vMSdat"
        assert tuple(xv.shape) == (100, 101, 101) and tuple(yv.shape) == (100, 101, 101)


def test_archival_adam_shim_importable() -> None:
    shim = Path("code/Adam.py")
    if shim.is_file():
        spec = importlib.util.spec_from_file_location("Adam", shim)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        assert mod.Adam is torch.optim.Adam


@pytest.mark.parametrize("normalize", [False, True])
def test_composite_trainer_reduces_error(normalize: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 16, 16)
    y = 2.0 * x + 0.5
    cfg = FnoElasticityConfig(
        modes1=4, modes2=4, width=12, padding=2, batch_size=4, epochs=6,
        learning_rate=2e-2, normalize=normalize, device="cpu",
    )
    trainer = CompositeTrainer(cfg)
    hist = trainer.fit(x[:6], y[:6], x[6:], y[6:])
    assert hist[-1].train_rel_l2 < hist[0].train_rel_l2
