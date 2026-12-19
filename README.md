# Fourier Neural Operator Learning of Elasticity

This project applies the 2D Fourier Neural Operator (FNO) to predict stress fields in heterogeneous composite materials governed by linear elasticity (developed from Cornell course [CEE6736](https://classes.cornell.edu/browse/roster/FA21/class/CEE/6736), adapted from [Neural Operator](https://github.com/neuraloperator/neuraloperator)).

![](doc/fno_project_cee6736.png)

## Modern PyTorch 2 Package

The repository now includes a unified, installable PyTorch 2 package (`fno_elasticity/`) that replaces the legacy duplicated training scripts and fixes the missing `Adam` import, unclosed HDF5 handles, and optional field normalization while preserving all original files in `code/`, `data/`, `postprocessing/`, and `simulations/`.

### Installation

```bash
pip install -e .
```

### Quick Start

```bash
python -m fno_elasticity.cli --data path/to/train_1024.mat --modes 16 --width 32 --epochs 10
```

Pass `--normalize` to activate pointwise Gaussian normalization during training and decoding.

### Run Tests

```bash
pytest -v
```

## Repository Layout

- `fno_elasticity/`: modern PyTorch 2 package (`config.py`, `data.py`, `models.py`, `losses.py`, `trainer.py`, `cli.py`).
- `tests/`: automated unit tests covering resolution invariance, MAT reading, normalizer modes, Sobolev losses, and training convergence.
- `code/`: archival scripts from the original course project.
- `data/`, `simulations/`, `postprocessing/`, `doc/`: original COMSOL models, MATLAB post-processing scripts, datasets, and project reports.

## Citation

```bibtex
@misc{hanfengzhai_FNO-Elasticity,
  author       = {Zhai, Hanfeng},
  title        = {FNO-Elasticity: Fourier Neural Operator Learning of Elasticity},
  year         = {2023},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/hanfengzhai/FNO-Elasticity/}}
}
```
