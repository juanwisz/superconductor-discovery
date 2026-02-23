# BEE-NET CSO Inference — Critical Parameters & Debugging Knowledge

## Symptom recognition: How to tell if inference is broken

**If predicted lambda > 3 for ANY compound**: you have the `num_neighbors` bug. Real lambda maxes at ~2-3 even for the strongest superconductors. Lambda of 5-50 means normalization is broken.

**If ensemble members give inconsistent results**: you forgot `copy.deepcopy(data)`. The model mutates `data.x` and `data.z` in-place.

**If `from utils.model import PeriodicNetwork` imports wrong module**: namespace collision with `src/utils/`. Check `sys.path` ordering.

## Three bugs fixed (2026-02-22)

These caused >50x error in lambda before being identified. The bugs were discovered when MgB2 returned lambda=27.4 (experimental 0.87) and Nb returned lambda=5.2 (experimental 1.05) — values 50-100x above the paper's reported MAE of 0.21.

### Bug 1 (CRITICAL): `num_neighbors=16.85` (was 1.0)

**The math:** e3nn `Convolution.forward()` does `x = scatter(...).div(self.num_neighbors**0.5)` at every layer (2 layers). With `num_neighbors=1.0`, no normalization occurs. Outputs are `sqrt(N)` too large per layer, compounding: `sqrt(~16)^2 ≈ 16x` amplification through 2 conv layers, directly inflating alpha2F -> lambda -> Tc.

**How 16.85 was computed:** Mean from all 806 training structures using `get_neighbors(df, df.index).mean()` at r_max=4.0 with self_interaction=True. Initially computed as ~15.4 from our validation structures, then corrected to 16.8463 from the full training set. Rounded to 16.85 in code.

### Bug 2: Skip bin 0 in integration

Our code summed all 51 bins. Paper's `cal_lamb`: `for i in range(1, len(freq_w))` — skips bin 0. Bin 0 at omega=0.25 meV -> 1/omega = 4.0 meV^-1, amplifying any noise in the first bin.

### Bug 3: `mu*=0.09` (was 0.1)

~10% effect on Tc. Paper's Pred_CSO notebook uses 0.09, not the textbook default.

## Model initialization

```python
from utils.model import PeriodicNetwork

init_dict = dict(
    in_dim=118, em_dim=64,
    irreps_in='64x0e', irreps_out='51x0e',  # 51 frequency bins
    irreps_node_attr='64x0e', layers=2, mul=32, lmax=1,
    max_radius=4.0, num_neighbors=16.85, reduce_output=True, p=0.0
)
model = PeriodicNetwork(**init_dict)
model.load_state_dict(torch.load(f'external/BETE-NET/CSO/model_cso_{i}.pt'))
```

## Critical runtime gotchas

### 1. Model mutates `data.x` and `data.z` in-place
**Symptom:** First ensemble member is correct, subsequent members produce garbage.
**Fix:** `copy.deepcopy(data)` before each model call.

### 2. Namespace collision with `src/utils/`
**Symptom:** `ImportError` or wrong module imported when doing `from utils.model import PeriodicNetwork`.
**Fix:** `_load_betenet_modules()` in `run_pipeline.py` saves `sys.path`, removes cached `utils` from `sys.modules`, prepends `external/BETE-NET/`, imports, then restores.

### 3. `torch_scatter` ABI mismatch
**Symptom:** `torch_scatter.scatter_mean` crashes or gives wrong results (compiled for PyTorch 2.8, running on 2.3).
**Fix:** Patched `external/BETE-NET/utils/model.py` to use `torch_geometric.utils.scatter` instead. The file had a `_scatter_mean` helper but the classes still referenced `torch_scatter.scatter_mean` directly.

### 4. CSO mode data construction
`build_data()` from `utils/data.py` constructs PyG Data from ASE Atoms. For CSO (no phonon/eDOS embedding): 118-dim atomic mass one-hot as `x`, type one-hot as `z`. No `batch` field is set — the pipeline adds `data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)`.

## Allen-Dynes formula

```
Tc = (omega_log / 1.2) * exp(-1.04 * (1 + lambda) / (lambda - mu_star * (1 + 0.62 * lambda)))
```

Where mu_star = 0.09, lambda and omega_log computed from the 51-bin alpha2F output (skipping bin 0).

## Ensemble

50 CSO models (`model_cso_0.pt` through `model_cso_49.pt`, ~19.7 MB each). Report mean and std of Tc. Large std relative to mean = model is uncertain (confident for Nb, guessing for everything else).

## Repo setup gotchas

- Repo is `henniggroup/BETE-NET` — NOT `BEE-NET` (paper renamed it, GitHub kept old name). `github.com/henniggroup/BEE-NET` returns 404.
- 5.6 GB total — downloaded selectively via GitHub API, not git cloned. A prior session tried git clone and got stuck at 68MB with LFS placeholders (14-byte files containing `"404: Not Found"`).
- Download script: `scripts/download_betenet_models.py`
- Requires: e3nn, torch_geometric
