from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FnoElasticityConfig:
    """Configuration for 2D Fourier Neural Operator elasticity training."""

    modes1: int = 16
    modes2: int = 16
    width: int = 32
    padding: int = 9
    batch_size: int = 5
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    step_size: int = 10
    gamma: float = 0.5
    normalize: bool = False
    seed: int = 0
    device: str = "auto"

    def validate(self) -> None:
        if self.modes1 <= 0 or self.modes2 <= 0:
            raise ValueError("modes1 and modes2 must be positive")
        if self.width <= 0:
            raise ValueError("width must be positive")
        if self.padding < 0:
            raise ValueError("padding must be non-negative")
        if self.batch_size <= 0 or self.epochs < 0:
            raise ValueError("batch_size must be positive and epochs non-negative")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
