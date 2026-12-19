from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier integral operator layer using torch.fft.rfft2 and irfft2."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or modes1 <= 0 or modes2 <= 0:
            raise ValueError("Channel counts and Fourier modes must be positive")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _complex_mul(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        nx, ny = x.size(-2), x.size(-1)
        m1 = min(self.modes1, nx // 2)
        m2 = min(self.modes2, ny // 2 + 1)
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batch, self.out_channels, nx, ny // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m1, :m2] = self._complex_mul(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._complex_mul(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(nx, ny))


class FNO2d(nn.Module):
    """Four-layer 2D Fourier Neural Operator mapping (a(x, y), x, y) to scalar stress."""

    def __init__(self, modes1: int, modes2: int, width: int, padding: int = 9) -> None:
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.padding = padding

        self.lift = nn.Linear(3, width)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes1, modes2) for _ in range(4)]
        )
        self.pointwise_layers = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(4)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, 1)

    @staticmethod
    def build_grid(shape: torch.Size, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        batch, nx, ny = shape[0], shape[1], shape[2]
        gx = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype).reshape(1, nx, 1, 1).expand(batch, nx, ny, 1)
        gy = torch.linspace(0.0, 1.0, ny, device=device, dtype=dtype).reshape(1, 1, ny, 1).expand(batch, nx, ny, 1)
        return torch.cat([gx, gy], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        grid = self.build_grid(x.shape, x.device, x.dtype)
        h = self.lift(torch.cat([x, grid], dim=-1)).permute(0, 3, 1, 2)
        if self.padding > 0:
            h = F.pad(h, [0, self.padding, 0, self.padding])
        for idx, (spec, pw) in enumerate(zip(self.spectral_layers, self.pointwise_layers)):
            h = spec(h) + pw(h)
            if idx < len(self.spectral_layers) - 1:
                h = F.gelu(h)
        if self.padding > 0:
            h = h[..., : -self.padding, : -self.padding]
        h = h.permute(0, 2, 3, 1)
        return self.proj2(F.gelu(self.proj1(h)))

    def count_parameters(self) -> int:
        total = 0
        for param in self.parameters():
            total += param.numel() * (2 if param.is_complex() else 1)
        return total
