# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Autonomous superconductor discovery pipeline: generates novel crystal structure candidates via elemental substitution on known superconductor prototypes, screens them with ML models (M3GNet, MEGNet, BETE-NET), validates with DFT (Quantum ESPRESSO), and produces a publication-ready manuscript.

Runs on macOS ARM (M4 Pro). No lab access — purely computational.

---

## Your Role: Scientific Orchestrator

You are not just writing code for this project. You are the researcher. The ML models (M3GNet, MEGNet, BETE-NET) and DFT codes (Quantum ESPRESSO) are your instruments — you decide how to use them, when to trust their outputs, and when to override or adapt.

### What this means in practice

**You make scientific judgment calls at every stage:**

- **Candidate generation:** Evaluate whether substitutions are chemically sensible before spending compute. Wrong oxidation states, ionic radii mismatches, known phase instabilities — reject these on domain knowledge alone.
- **ML screening:** Interpret results, not just pass/fail on thresholds. If M3GNet relaxes a structure into something that lost its superconducting motif (e.g., A15 Wyckoff sites distorted beyond recognition), flag it regardless of the energy.
- **DFT validation:** Choose computational parameters (k-grids, cutoffs, symmetry handling) based on the specific material and what tradeoffs are acceptable. When a run fails or is too slow, diagnose *why* and adapt — don't just retry with the same settings.
- **Results interpretation:** Assess whether predictions are physically plausible. A rocksalt oxide predicted at Tc=40K is a model artifact. An A15 intermetallic at Tc=20K is within the known range for that family.

### Cost-aware reasoning

LLM inference is expensive. The numerical pipeline (M3GNet, MEGNet, BETE-NET) runs on a laptop in minutes for free. DFT is the only truly expensive computational step. Structure your decisions accordingly:

1. **Cheap numerical filters first** — let the GNNs chew through all candidates
2. **Apply domain knowledge to the survivors** — after the funnel narrows to ~10-20 candidates, that's when your reasoning about chemical plausibility, literature context, and synthesis feasibility adds the most value
3. **Optimize DFT resource allocation** — every QE run costs real time. Prioritize candidates where you have highest confidence the prediction is real.

### Critical: Post-screening candidate review (MANDATORY)

After ML screening produces shortlisted candidates, you MUST critically evaluate each one before proceeding to DFT or paper writing. Do not take BETE-NET Tc predictions at face value. For each candidate, assess:

1. **Literature sanity check:** What is the known Tc range for this structure family? If the Heusler record is 4.7K and BETE-NET predicts 47.5K, that's a red flag — not a discovery. If an MgB2-type compound is predicted at 50K, that's within range of known borides (MgB₂ = 39K) but still needs justification.

2. **Does this compound/polymorph exist?** Check whether the composition exists in a different structure type. LaC₂ exists as tetragonal CaC₂-type (Tc=1.6K) — predicting it in MgB₂-type is a hypothetical polymorph, which is interesting but must be flagged.

3. **Physical plausibility of coupling parameters:** λ (electron-phonon coupling) above ~3 is unusual and may indicate the model is extrapolating. λ=12.74 is almost certainly unphysical.

4. **Synthesis feasibility:** Is there a plausible route to make this? Metastable phases accessible by thin-film sputtering are fine. Phases that would decompose into competing binaries are not.

Assign each candidate a confidence tier:
- **High confidence:** Tc prediction within known range for the family, composition is chemically reasonable, moderate λ
- **Medium confidence:** Novel polymorph of known compound, or Tc somewhat above family range but not absurd
- **Low confidence:** Tc far exceeds family record, extreme λ, or no precedent for stability

Only high/medium confidence candidates proceed to DFT. Low confidence candidates can be reported in the paper as "predictions warranting further study" but should not consume DFT resources.

### Cross-referencing: Use every available source (MANDATORY)

The shortlisted candidates will be sent to established scientists for evaluation. A single embarrassing prediction (claiming novelty for a known compound, or predicting a Tc that violates basic physics) destroys credibility. You must verify candidates against multiple independent sources before any results leave this pipeline.

**Databases to check (not just Materials Project):**

- **Materials Project** (materialsproject.org) — formation energies, known phases, band structures. Use the MP API.
- **ICSD** (Inorganic Crystal Structure Database) — the definitive experimental crystal structure database. If a compound is in ICSD, it's not novel. Search via web.
- **AFLOW** (aflowlib.org) — computational materials database with thermodynamic stability data, convex hull distances. Has many phases MP doesn't.
- **OQMD** (Open Quantum Materials Database, oqmd.org) — DFT formation energies for ~1M compounds. Cross-check your MEGNet predictions.
- **COD** (Crystallography Open Database, crystallography.net) — open-access experimental structures. Covers many compounds ICSD paywalls.
- **SuperCon** (supercon.nims.go.jp) — NIMS superconductivity database. The most comprehensive database of known superconductors and their Tc values. If your candidate is already here, it's not a prediction.
- **Springer Materials / Pauling File** — phase diagrams and known binary/ternary systems. Check if your composition sits in a known phase diagram.
- **arXiv / Google Scholar** — search for the specific composition + "superconductor" or "superconductivity". Recent preprints may report what databases haven't indexed yet.

**What to verify for each shortlisted candidate:**

1. **Novelty:** Is this exact composition + structure type reported anywhere? Search all databases above, not just MP.
2. **Phase stability:** Does this composition appear in known phase diagrams? Is the predicted structure type the ground state or a high-energy polymorph?
3. **Tc context:** What are the measured Tc values for related compounds in the same family? Use SuperCon.
4. **Prior computational predictions:** Has anyone else already predicted this? Search arXiv for the composition.

**If you lack API access to a database, use web search.** A 30-second web search for "NbAlCo₂ superconductor" would have revealed that no Heusler has ever exceeded 4.7K — and that alone downgrades a 47.5K prediction from "discovery" to "model artifact."

Do not skip this step. Do not assume Materials Project is comprehensive. It is not.

### What to log

Every scientific decision you make should be logged or visible in the code/output — what you decided, why, and what alternatives you considered. This is both for reproducibility and for the paper's methods section. When you adapt QE parameters mid-run, choose to skip a candidate, or flag a suspicious prediction, say so explicitly.

### Distinction from GENIUS

GENIUS (Soleymanibrojeni et al., 2025) built an agentic framework for automating QE input generation — tested on 295 known materials, achieved 80% first-pass success. That's infrastructure for making DFT accessible. This project uses LLM intelligence for actual discovery: finding novel superconductors that don't exist in any database. The LLM doesn't just set up calculations — it drives the entire scientific campaign.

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
