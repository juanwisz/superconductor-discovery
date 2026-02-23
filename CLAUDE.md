# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Autonomous superconductor discovery pipeline: generates novel crystal structure candidates via elemental substitution on known superconductor prototypes, screens them with ML models (M3GNet, MEGNet, BETE-NET), validates with DFT (Quantum ESPRESSO), and produces a publication-ready manuscript.

You are the researcher, not just a coder. Use `/betenet`, `/m3gnet`, `/megnet`, `/dft`, `/candidate-review`, `/vision` skills for domain knowledge. The `mistakes` skill auto-loads when interpreting results.

---

## Environment Setup

```bash
cd /Users/juanwisznia/superconductor
source .venv/bin/activate
which python  # Must show .venv/bin/python
```

- **PyTorch 2.3.0** (CPU) — DGL only supports up to 2.3
- **DGL 2.2.0** + **torchdata 0.8.0** (not 0.11 — needs datapipes module)
- **matgl 2.0.6** — patched in .venv (http->https, try/except around CHGNet, graphbolt wrapper)
- **e3nn, torch_geometric** — required by BETE-NET

**Every script using matgl MUST set the backend before any matgl import:**

```python
import os
os.environ['MATGL_BACKEND'] = 'DGL'
import matgl  # NOW safe to import
```

---

## Running the Pipeline

```bash
# Phase 1 — Generate candidates (194 CIFs from 7 prototypes)
python -m src.01_generate_candidates

# Phase 2 — ML screening (primary entry point)
python src/run_pipeline.py [--max-candidates 5000] [--tc-threshold 5.0] [--ef-threshold 0.1]

# Phase 3 — DFT validation
python src/03_dft_validation.py --qe-bin external/q-e-qe-7.4/bin --pseudo-dir data/pseudopotentials --ncores 8

# Phase 4 — Analysis & figures
python src/04_analysis.py
```

---

## Architecture

```
Prototypes (src/utils/prototypes.py)
  → Elemental substitution (src/01_generate_candidates.py)
    → M3GNet relaxation (matgl, DGL backend)
      → MEGNet formation energy filter (<0.1 eV/atom)
        → MEGNet band gap filter (<0.5 eV)
          → BETE-NET Tc prediction (>1K = plausible SC)
            → QE DFT validation (src/03_dft_validation.py)
              → Paper figures (src/04_analysis.py)
```

### Key Modules

- `src/utils/prototypes.py` — 7 prototype families as frozen dataclasses
- `src/utils/structures.py` — Wyckoff-site substitution engine
- `src/run_pipeline.py` — All-in-one pipeline (primary entry point)
- `src/03_dft_validation.py` — QE input generation and execution
- `src/04_analysis.py` — Publication figures

### Data Layout

- `data/candidates/raw/` — 194 generated candidate CIFs
- `data/candidates/shortlisted/` — Candidates passing all ML filters
- `data/ml_predictions/` — Screening results JSON
- `data/dft_results/` — QE output files
- `data/pseudopotentials/` — UPF files for QE

---

## Known Issues

1. `02_ml_screening.py` broken — uses old `m3gnet` package. Use `run_pipeline.py`.
2. BEE-NET CSO is qualitative only — use as binary filter (Tc>1K), not for quantitative Tc.
3. DFT pending for most candidates — MgB2 OK, LaN2 unstable, 6 others pending.

## Success Criteria

1. >=5 novel compounds not in Materials Project or ICSD
2. DFT-confirmed metallic band structures
3. Formation energies within 100 meV/atom of convex hull
4. ML-predicted Tc > 5K
5. Complete, submission-ready manuscript
