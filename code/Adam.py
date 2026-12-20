"""Backward-compatibility shim for archival composite scripts importing `from Adam import Adam`."""

from torch.optim import Adam

__all__ = ["Adam"]
