from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import scipy.io
import torch


class MatFieldReader:
    """Load legacy MATLAB v5/v7 and HDF5 v7.3 `.mat` files with clean file cleanup."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise ValueError(f"MAT file not found: {self.file_path}")

    def available_fields(self) -> list[str]:
        try:
            data = scipy.io.loadmat(str(self.file_path))
            return sorted(k for k in data if not k.startswith("__"))
        except (NotImplementedError, ValueError, OSError):
            with h5py.File(str(self.file_path), "r") as handle:
                return sorted(k for k in handle.keys() if not k.startswith("#"))

    def read_field(self, field: str, to_torch: bool = True) -> np.ndarray | torch.Tensor:
        try:
            data = scipy.io.loadmat(str(self.file_path))
            if field not in data:
                raise KeyError(f"Field {field!r} not found in {self.file_path}")
            arr = np.asarray(data[field], dtype=np.float32)
        except (NotImplementedError, ValueError, OSError):
            with h5py.File(str(self.file_path), "r") as handle:
                if field not in handle:
                    raise KeyError(f"Field {field!r} not found in {self.file_path}")
                raw = handle[field][()]
                arr = np.transpose(raw, axes=tuple(range(raw.ndim - 1, -1, -1))).astype(np.float32)
        if to_torch:
            return torch.from_numpy(np.ascontiguousarray(arr))
        return arr

    def read_first_available(
        self, candidates: tuple[str, ...], to_torch: bool = True
    ) -> tuple[str, np.ndarray | torch.Tensor]:
        fields = set(self.available_fields())
        for name in candidates:
            if name in fields:
                return name, self.read_field(name, to_torch=to_torch)
        raise KeyError(f"None of {candidates} found in {self.file_path}; available={sorted(fields)}")


class FieldNormalizer:
    """Pointwise Gaussian normalizer with optional identity mode matching original runs."""

    def __init__(self, tensor: torch.Tensor, enabled: bool = False, eps: float = 1e-5) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.enabled = bool(enabled)
        self.eps = float(eps)
        self.mean = torch.mean(tensor, dim=0)
        self.std = torch.std(tensor, dim=0, unbiased=False)

    def to(self, device: torch.device) -> FieldNormalizer:
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def encode(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return tensor
        return (tensor - self.mean) / (self.std + self.eps)

    def decode(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return tensor
        return tensor * (self.std + self.eps) + self.mean
