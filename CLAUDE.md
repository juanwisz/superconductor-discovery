# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Autonomous superconductor discovery pipeline: generates novel crystal structure candidates via elemental substitution on known superconductor prototypes, screens them with ML models (M3GNet, MEGNet, BETE-NET), validates with DFT (Quantum ESPRESSO), and produces a publication-ready manuscript.

Runs on macOS ARM (M4 Pro). No lab access — purely computational.

---

## Environment Setup (Critical)

```bash
cd /Users/juanwisznia/superconductor
source .venv/bin/activate
which python  # Must show .venv/bin/python
```

### Python Environment Constraints

- **PyTorch 2.3.0** (CPU) — downgraded from 2.8 because DGL only supports up to 2.3
- **DGL 2.2.0** — required by matgl's M3GNet/MEGNet backend
- **torchdata 0.8.0** — DGL needs `datapipes` module, removed in newer torchdata
- **matgl 2.0.6** — patched (see below)
- **e3nn, torch_geometric** — required by BETE-NET

### Patched Files in .venv (Fragile — will be lost on reinstall)

1. **`.venv/.../matgl/config.py`** — Changed `PRETRAINED_MODELS_BASE_URL` from `http://` to `https://` (port 80 blocked on this network)
2. **`.venv/.../matgl/models/__init__.py`** — Added try/except around DGL model imports to prevent cascade failures
3. **`.venv/.../dgl/graphbolt/__init__.py`** — Wrapped imports in try/except for missing torchdata.datapipes

### MATGL_BACKEND Ordering (Critical)

**Every script that uses matgl MUST set the backend before any matgl import:**

```python
import os
os.environ['MATGL_BACKEND'] = 'DGL'
# NOW import matgl
import matgl
```

If matgl is imported before setting the backend, it caches PYG layers and M3GNet/MEGNet models will fail with `cannot import name 'EmbeddingBlock'`.

---

## Running the Pipeline

### Phase 1 — Generate candidates
```bash
python -m src.01_generate_candidates
```
Produces CIF files and metadata JSON in `data/candidates/raw/`. Currently 194 candidates from 7 prototype families.

### Phase 2 — ML screening (run_pipeline.py)
```bash
python src/run_pipeline.py [--max-candidates 5000] [--tc-threshold 5.0] [--ef-threshold 0.1]
```
This is the integrated pipeline (generates + screens). Uses matgl M3GNet for relaxation, then a VEC-based Tc heuristic. **Needs updating to use BETE-NET for Tc prediction instead of the heuristic.**

### Phase 2 — ML screening (standalone)
```bash
python -m src.02_ml_screening
```
Reads from `data/candidates/raw/`, applies M3GNet relaxation + MEGNet formation energy + Tc filter. **Currently broken: imports old `m3gnet` package (ASE API changed). Use `run_pipeline.py` instead or update to use matgl.**

### Phase 3 — DFT validation
```bash
python src/03_dft_validation.py --qe-bin /path/to/pw.x --pseudo-dir data/pseudopotentials --ncores 8
```
Requires compiled Quantum ESPRESSO (`pw.x`). QE source is at `external/q-e-qe-7.4/` but **not yet compiled**.

### Phase 4 — Analysis & figures
```bash
python src/04_analysis.py
```
Reads screening results from `data/ml_predictions/`, generates publication figures in `figures/` and `paper/figures/`.

---

## Architecture

### Pipeline Flow

```
Prototypes (src/utils/prototypes.py)
  → Elemental substitution (src/01_generate_candidates.py)
    → CIF files in data/candidates/raw/
      → M3GNet relaxation (matgl, DGL backend)
        → MEGNet formation energy filter
          → BETE-NET Tc prediction (external/BETE-NET/)
            → Shortlisted candidates
              → QE DFT validation (src/03_dft_validation.py)
                → Paper figures (src/04_analysis.py)
```

### Key Modules

- **`src/utils/prototypes.py`** — Defines 7 crystal prototype families (A15, MgB2, NaCl, ThCr2Si2, BCC, Laves_C15, Heusler_L21) as frozen dataclasses with `build_structure()` method
- **`src/utils/structures.py`** — Wyckoff-site elemental substitution engine with `SUBSTITUTION_MAP` and `CandidateMaterial` dataclass
- **`src/utils/elements.py`** — Element classification (light elements, transition metals) and substitution utilities
- **`src/run_pipeline.py`** — All-in-one pipeline: generation + M3GNet screening + Tc heuristic. This is the primary entry point.
- **`src/01_generate_candidates.py`** — Standalone candidate generation from seed structures
- **`src/02_ml_screening.py`** — Standalone ML screening (needs migration from old m3gnet to matgl)
- **`src/03_dft_validation.py`** — QE input generation (vc-relax, SCF, bands) and execution
- **`src/04_analysis.py`** — Publication figures: screening funnel, Tc distribution, Ef vs Tc scatter, element frequency, LaTeX table

### External Dependencies

- **`external/BETE-NET/`** — Selectively downloaded from `github.com/henniggroup/BETE-NET` (repo is 5.6 GB, can't git clone). Contains:
  - `utils/model.py` — `PeriodicNetwork` (e3nn equivariant GNN). Patched: replaced `torch_scatter.scatter_mean` with native PyTorch scatter via `torch_geometric.utils.scatter`
  - `utils/data.py` — `build_data()` constructs PyG Data from ASE Atoms. For CSO mode (no phonon/eDOS embedding): 118-dim atomic mass one-hot as `x`, type one-hot as `z`
  - `CSO/model_cso_{0-4}.pt` — 5 of 100 ensemble model weights (~19.7 MB each)
- **`external/GENIUS/`** — GENIUS agentic workflow framework (cloned)
- **`external/q-e-qe-7.4/`** — Quantum ESPRESSO source (not compiled)

### BETE-NET Inference (Critical Details)

```python
# Model architecture (from training.py get_model())
PeriodicNetwork(in_dim=118, em_dim=64,
    irreps_in='64x0e', irreps_out='51x0e',  # 51 frequency bins
    irreps_node_attr='64x0e', layers=2, mul=32, lmax=1,
    max_radius=4.0, num_neighbors=<computed>, reduce_output=True, p=0.0)
```

- **Model mutates `data.x` and `data.z` in-place** during forward pass (via `F.relu(self.em(data.x))`). You **must `copy.deepcopy(data)` before each model call** when running ensemble predictions.
- Output: 51-bin predicted Eliashberg spectral function alpha2F(omega) on frequency grid `np.arange(0.25, 101, 2)` meV
- Tc computed via Allen-Dynes formula from lambda and omega_log derived from predicted alpha2F
- Tested on BCC Nb: lambda=1.133, omega_log=188.4 K, Tc=15.68 K (experimental: 9.3 K)

---

## Data Layout

- `data/seed_structures/` — CIF files of known superconductor prototypes
- `data/candidates/raw/` — 194 generated candidate CIFs + `candidates_metadata.json`
- `data/candidates/shortlisted/` — Candidates that pass all ML filters
- `data/ml_predictions/` — Screening results JSON
- `data/dft_results/` — QE output files
- `data/pseudopotentials/` — UPF files for QE

---

## Known Issues / TODO

1. **`02_ml_screening.py` broken** — Uses old `m3gnet` package which has `ExpCellFilter` import error with current ASE. Must migrate to matgl.
2. **Tc prediction is heuristic** — `run_pipeline.py` uses VEC-based Matthias rules, not BETE-NET. Needs integration.
3. **Only 5 of 100 BETE-NET CSO models downloaded** — For proper bootstrapped uncertainty, download more from `github.com/henniggroup/BETE-NET/tree/main/CSO/`
4. **torch-scatter ABI warnings** — Compiled for PyTorch 2.8, running on 2.3. Non-fatal but noisy.
5. **QE not compiled** — Source at `external/q-e-qe-7.4/`, needs `./configure && make all` on ARM macOS

---

## Key References

- Gibson et al. (2026) "BEE-NET / BETE-NET" — npj Computational Materials. GitHub: `henniggroup/BETE-NET`
- Chen & Ong (2022) "M3GNet" — Nature Computational Science 2, 718-728
- Soleymanibrojeni et al. (2025) "GENIUS" — arXiv:2512.06404
- Materials Project API: https://materialsproject.org/api

## Success Criteria

1. >=5 novel compounds not in Materials Project or ICSD
2. DFT-confirmed metallic band structures
3. Formation energies within 100 meV/atom of convex hull
4. ML-predicted Tc > 5K
5. Complete, submission-ready manuscript
