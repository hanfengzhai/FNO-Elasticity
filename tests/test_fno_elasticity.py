from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from fno_elasticity.config import FnoElasticityConfig
from fno_elasticity.data import FieldNormalizer, MatFieldReader
from fno_elasticity.losses import RelativeLpLoss, SobolevLoss
from fno_elasticity.models import FNO2d
from fno_elasticity.trainer import CompositeTrainer


def test_fno2d_resolution_invariance_and_parameter_count() -> None:
    model = FNO2d(modes1=6, modes2=6, width=12, padding=4)
    assert model.count_parameters() > 0
    for grid_n in (16, 24):
        x = torch.randn(2, grid_n, grid_n, 1)
        out = model(x)
        assert out.shape == (2, grid_n, grid_n, 1)


def test_field_normalizer_identity_and_active_modes() -> None:
    data = torch.tensor([[1.0, 5.0], [3.0, 9.0], [5.0, 13.0]])
    off = FieldNormalizer(data, enabled=False)
    assert torch.allclose(off.encode(data), data)
    assert torch.allclose(off.decode(data), data)

    on = FieldNormalizer(data, enabled=True)
    enc = on.encode(data)
    assert torch.allclose(enc.mean(dim=0), torch.zeros(2), atol=1e-5)
    assert torch.allclose(on.decode(enc), data, atol=1e-4)


def test_relative_lp_and_sobolev_zero_identity() -> None:
    y = torch.randn(3, 16, 16)
    assert RelativeLpLoss()(y, y).item() == pytest.approx(0.0, abs=1e-7)
    assert SobolevLoss(order=1)(y, y).item() == pytest.approx(0.0, abs=1e-7)


def test_mat_reader_round_trip(tmp_path: Path) -> None:
    mat_file = tmp_path / "sample.mat"
    arr = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
    scipy.io.savemat(str(mat_file), {"xdata": arr})
    loaded = MatFieldReader(mat_file).read_field("xdata", to_torch=True)
    assert torch.allclose(loaded, torch.from_numpy(arr))


@pytest.mark.parametrize("normalize", [False, True])
def test_composite_trainer_reduces_error(normalize: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 16, 16)
    y = 2.0 * x + 0.5
    cfg = FnoElasticityConfig(
        modes1=4,
        modes2=4,
        width=12,
        padding=2,
        batch_size=4,
        epochs=6,
        learning_rate=2e-2,
        normalize=normalize,
        device="cpu",
    )
    trainer = CompositeTrainer(cfg)
    hist = trainer.fit(x[:6], y[:6], x[6:], y[6:])
    assert hist[-1].train_rel_l2 < hist[0].train_rel_l2
    pred = trainer.predict(x[6:])
    assert pred.shape == y[6:].shape
