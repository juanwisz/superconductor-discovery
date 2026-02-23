---
description: M3GNet structural relaxation — model details, matgl backend setup, and validation results
---

# M3GNet Structural Relaxation

M3GNet (Materials 3-body Graph Network) performs universal potential energy surface prediction, used here for crystal structure relaxation.

## Model

`M3GNet-MP-2021.2.8-PES` via matgl. Trained on Materials Project DFT data.

## Critical setup

```python
import os
os.environ['MATGL_BACKEND'] = 'DGL'  # MUST be before any matgl import
import matgl
from matgl.ext.ase import M3GNetCalculator, Relaxer
```

## Error recognition

### `cannot import name 'EmbeddingBlock' from 'matgl.layers'`
**Cause:** matgl was imported before setting `MATGL_BACKEND=DGL`. Python cached PYG layers on first import. Re-setting the backend does NOT trigger re-import.
**Fix:** Set `os.environ['MATGL_BACKEND'] = 'DGL'` at the very top of the script, before any matgl import. There is no other fix — you must restart the Python process.

### `ConnectTimeoutError: Connection to github.com timed out (port 80)`
**Cause:** matgl v2.0.6 hardcodes `http://` URL for model downloads. Port 80 blocked on this network.
**Fix:** Already patched in `.venv/.../matgl/config.py`: changed `PRETRAINED_MODELS_BASE_URL` from `http://` to `https://`. Will be lost on reinstall.

### `FileNotFoundError: Cannot find DGL C++ graphbolt library at .../libgraphbolt_pytorch_2.8.0.dylib`
**Cause:** DGL 2.2 only ships .dylib up to PyTorch 2.3.0. Won't work with newer PyTorch.
**Fix:** Use PyTorch 2.3.0. Already patched: `dgl/graphbolt/__init__.py` wrapped in try/except, and `matgl/models/__init__.py` has try/except around CHGNet import (CHGNet triggers the DGL graphbolt chain, not needed for M3GNet).

### `ImportError: cannot import name 'ExpCellFilter' from 'ase.constraints'`
**Cause:** ASE 3.27+ renamed `ExpCellFilter` to `FrechetCellFilter`. The old standalone `m3gnet` package (used by `02_ml_screening.py`) is broken.
**Fix:** Don't use old `m3gnet` package. Use `matgl` via `run_pipeline.py`. `02_ml_screening.py` is permanently broken.

## Pipeline role

Filter 1 (first ML stage). Relaxes candidate structures to local energy minimum. Structures that don't converge or distort beyond recognition are flagged.

## Validation

6/6 known superconductors within 1.5% of experimental lattice parameters. See [validation.md](validation.md). **Verdict: TRUSTABLE.**

## Dependencies

- matgl 2.0.6 (patched), DGL 2.2.0, PyTorch 2.3.0, torchdata 0.8.0
- Three patches in .venv (fragile — lost on reinstall):
  1. `matgl/config.py`: http -> https
  2. `matgl/models/__init__.py`: try/except around CHGNet import
  3. `dgl/graphbolt/__init__.py`: try/except wrapper
