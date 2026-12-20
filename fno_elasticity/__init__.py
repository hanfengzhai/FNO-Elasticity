from __future__ import annotations

from fno_elasticity.config import FnoElasticityConfig
from fno_elasticity.data import FieldNormalizer, MatFieldReader
from fno_elasticity.losses import RelativeLpLoss, SobolevLoss
from fno_elasticity.models import FNO2d, SpectralConv2d
from fno_elasticity.trainer import CompositeTrainer, EpochMetrics

MatReader = MatFieldReader
UnitGaussianNormalizer = FieldNormalizer
LpLoss = RelativeLpLoss
HsLoss = SobolevLoss

__all__ = [
    "FnoElasticityConfig",
    "MatFieldReader",
    "MatReader",
    "FieldNormalizer",
    "UnitGaussianNormalizer",
    "RelativeLpLoss",
    "LpLoss",
    "SobolevLoss",
    "HsLoss",
    "SpectralConv2d",
    "FNO2d",
    "CompositeTrainer",
    "EpochMetrics",
]
