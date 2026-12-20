from __future__ import annotations

import torch


class RelativeLpLoss:
    """Relative L_p error across a batch of fields."""

    def __init__(self, p: int = 2, size_average: bool = True, eps: float = 1e-12) -> None:
        if p <= 0:
            raise ValueError("p must be positive")
        self.p = int(p)
        self.size_average = bool(size_average)
        self.eps = float(eps)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        batch = pred.shape[0]
        diff = torch.abs(pred.reshape(batch, -1) - target.reshape(batch, -1))
        ref = torch.abs(target.reshape(batch, -1))
        diff_norm = torch.norm(diff, self.p, dim=1)
        target_norm = torch.norm(ref, self.p, dim=1).clamp_min(self.eps)
        rel = diff_norm / target_norm
        return torch.mean(rel) if self.size_average else torch.sum(rel)


class SobolevLoss:
    """Frequency-weighted Sobolev H^k relative loss on 2D grids."""

    def __init__(self, order: int = 1, weights: tuple[float, ...] | None = None, eps: float = 1e-12) -> None:
        if order not in (0, 1, 2):
            raise ValueError("order must be 0, 1, or 2")
        self.order = int(order)
        self.weights = weights if weights is not None else tuple(1.0 for _ in range(order))
        self.base = RelativeLpLoss(p=2, size_average=True, eps=eps)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        nx, ny = pred.shape[1], pred.shape[2]
        x = pred.reshape(pred.shape[0], nx, ny, -1)
        y = target.reshape(target.shape[0], nx, ny, -1)
        kx = torch.fft.fftfreq(nx, d=1.0 / nx, device=x.device).abs().reshape(1, nx, 1, 1)
        ky = torch.fft.fftfreq(ny, d=1.0 / ny, device=x.device).abs().reshape(1, 1, ny, 1)
        x_ft = torch.fft.fftn(x, dim=(1, 2))
        y_ft = torch.fft.fftn(y, dim=(1, 2))

        scale = torch.ones((1, nx, ny, 1), device=x.device, dtype=x.dtype)
        k2 = kx ** 2 + ky ** 2
        if self.order >= 1:
            scale = scale + (self.weights[0] ** 2) * k2
        if self.order >= 2:
            scale = scale + (self.weights[1] ** 2) * (k2 ** 2)
        factor = torch.sqrt(scale)
        return self.base(x_ft * factor, y_ft * factor)
