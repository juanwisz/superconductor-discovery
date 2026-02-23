# Superconductor Discovery Pipeline

A computational tool that searches for new superconducting materials by combining crystal structure generation with machine learning screening, then validates the most promising candidates with quantum-mechanical calculations.

**The short version:** we start with 499 hypothetical crystal structures, filter them through three successive ML models in under an hour on a laptop, and identify 30 novel compounds that existing databases do not contain and that our models predict to be superconducting.

---

## What are superconductors, and why search for new ones?

Superconductors are materials that conduct electricity with zero resistance below a characteristic temperature called Tc (critical temperature). Above Tc, they behave like ordinary metals; below it, electrical current flows without any energy loss.

This property enables technologies like MRI machines, particle accelerators, and quantum computers. The catch: most known superconductors only work at extremely low temperatures (within a few degrees of absolute zero). Finding materials with higher Tc values would make these technologies cheaper and more practical.

Despite decades of research, discovering new superconductors has been largely a matter of trial and error. This project automates the search.

## How the pipeline works

The pipeline operates like a multi-stage filter. Each stage is cheaper and faster than the next, so we eliminate unlikely candidates early and spend expensive computation only on the most promising ones.

### Stage 1: Generate candidate crystal structures

Most known superconductors share one of a handful of crystal structure types. We start from seven of these "template" families:

| Family | Example compound | Known Tc range |
|--------|-----------------|----------------|
| A15 | Nb3Sn, Nb3Ge | 6 -- 23 K |
| MgB2-type | MgB2 | 5 -- 39 K |
| NaCl-type (rock salt) | NbN | 2 -- 17 K |
| ThCr2Si2 ("122") | BaFe2As2 | 2 -- 55 K |
| BCC (body-centered cubic) | Nb, V | 0.5 -- 9.3 K |
| Laves C15 | ZrV2 | 0.07 -- 10 K |
| Heusler L21 | Various | up to ~5 K |

For each template, we swap in different elements at each atomic site (e.g., replacing Nb with V in an A15 structure) and keep only chemically reasonable combinations. This produces **499 unique candidate compositions**.

### Stage 2: Relax the structures (M3GNet)

Real crystals settle into their lowest-energy arrangement. We simulate this relaxation using M3GNet, a neural network trained on hundreds of thousands of quantum-mechanical calculations from the Materials Project database. It predicts how atoms will rearrange, giving us realistic crystal structures in seconds rather than the hours a full quantum calculation would take.

All 499 candidates survive this step.

### Stage 3: Check thermodynamic stability (MEGNet)

A material can only exist if it is more stable than the combination of simpler compounds it could decompose into. We use MEGNet (another neural network) to predict:

- **Formation energy**: how much energy is released when the compound forms from its elements. Positive values mean the compound is unstable.
- **Band gap**: whether the material is a metal. Superconductors (of the conventional type we study) must be metallic.

Candidates with formation energy above 0.1 eV/atom or with a band gap above 0.5 eV are eliminated. **389 candidates remain** after this stage.

### Stage 4: Predict superconducting temperature (BEE-NET)

This is the core prediction step. BEE-NET is an equivariant graph neural network that predicts the Eliashberg spectral function -- a quantity that encodes how strongly electrons interact with lattice vibrations (phonons). Strong electron-phonon coupling is the mechanism behind conventional superconductivity.

From the predicted spectral function, we compute Tc using the Allen-Dynes formula, the standard theoretical expression for conventional superconductors.

We run 50 independently trained BEE-NET models on each candidate. This ensemble approach gives us both a prediction (the average) and a measure of confidence (the spread across models). **187 candidates** have a mean predicted Tc above 5 K.

### Stage 5: Convex hull stability

We cross-reference each candidate against the Materials Project phase diagram. The "energy above the convex hull" tells us how far a compound is from thermodynamic equilibrium. Materials within 100 meV/atom of the hull are generally considered synthesizable (many metastable materials in this range have been made in the lab). **111 candidates** pass this filter.

### Stage 6: Novelty check

We compare all surviving candidates against four databases of known superconductors and materials:

- **JARVIS SuperCon 3D** (1,058 DFT-computed entries)
- **SuperCon2 / NIMS** (40,324 experimental entries)
- **3DSC** (41,234 entries with crystal structures)
- **Materials Project** (624 relevant entries)

**30 candidates** are both thermodynamically stable and absent from all databases -- these are our novel predictions.

### Stage 7: DFT validation (in progress)

The most promising candidates undergo rigorous quantum-mechanical validation using Quantum ESPRESSO, including:

- Full structural relaxation
- Electronic band structure (confirms metallic behavior)
- Phonon frequencies (checks for dynamical stability -- imaginary frequencies mean the structure would spontaneously distort)

Two candidates have been validated so far: MgB2 (known superconductor, used to benchmark the pipeline) and LaN2 (found to be dynamically unstable in the MgB2-type structure).

## Key findings

### Screening funnel

```
499 candidates generated
 |  All survive M3GNet relaxation
410 pass formation energy filter
389 pass metallicity filter
187 have predicted Tc > 5 K
111 are thermodynamically stable
 62 are absent from Materials Project
 30 are novel AND stable AND predicted superconducting
```

### Most promising novel candidates

| Compound | Structure type | Predicted Tc (K) | On convex hull? | Notes |
|----------|---------------|-------------------|-----------------|-------|
| V3In | A15 | 14.5 | Yes | A15 family includes the best conventional superconductors. V3Si (17 K) and V3Ga (14 K) are known. |
| Ba(FeSi)2 | ThCr2Si2 | 19.4 | Yes | Related to the iron-based superconductor family (BaFe2As2). Si substitution is experimentally feasible. |
| TiV3 | Laves C15 | 25.7 | Yes | Related compound ZrV2 is a known superconductor (~8 K). Predicted Tc likely overestimated. |
| ScV3 | Laves C15 | 25.6 | Near hull | Similar to TiV3. |
| Ba(SiPd)2 | ThCr2Si2 | 15.7 | Yes | Palladium-based 122 compound. |

### Important caveats

The pipeline has known systematic biases that we discuss transparently:

- **Tc is typically overestimated.** For known compounds, the pipeline predicts MgB2 at 66 K (actual: 39 K) and Nb at 35 K (actual: 9.3 K). Predictions should be treated as order-of-magnitude estimates.
- **Laves and Heusler predictions are least reliable.** The experimentally known Tc ceiling for Heusler compounds is ~5 K, but the model predicts 20-25 K for some -- a clear overestimation.
- **Candidates containing magnetic elements (Cr, Mn, Fe, Co, Ni)** require additional scrutiny. Magnetism competes with superconductivity, and the models do not account for this.
- **Predicted coupling constants (lambda) above ~3 are likely unphysical.** Several candidates show lambda values of 5-17, indicating the model is extrapolating beyond its training data.
- **Uncertainty is high.** The median relative uncertainty (standard deviation / mean) across the 50-model ensemble is ~1.0. This means a prediction of "Tc = 20 K" really means "Tc is somewhere between roughly 0 and 40 K."

## Repository structure

```
superconductor/
|-- src/
|   |-- tools/                     # Modular CLI tools (JSON stdout, logs stderr)
|   |   |-- build_structure.py     # Build CIF from prototype + species
|   |   |-- generate_candidates.py # Wyckoff-site elemental substitution
|   |   |-- relax_m3gnet.py        # M3GNet structural relaxation
|   |   |-- predict_eform.py       # MEGNet formation energy
|   |   |-- predict_bandgap.py     # MEGNet band gap (MFI model)
|   |   |-- predict_tc.py          # BEE-NET CSO ensemble Tc prediction
|   |   |-- check_novelty.py       # Cross-reference against known databases
|   |   |-- qe_input.py            # QE input file generation
|   |   |-- qe_run.py              # QE calculation runner
|   |   |-- qe_parse.py            # QE output parser
|   |-- orchestrator.py            # Candidate table, scoring, summary
|   |-- 03_dft_validation.py       # Legacy DFT validation (being replaced)
|   |-- 04_analysis.py             # Publication figures and tables
|   |-- check_novelty.py           # Novelty check library
|   |-- utils/
|       |-- prototypes.py          # Crystal structure template definitions
|       |-- structures.py          # Elemental substitution engine
|       |-- betenet_bridge.py      # BEE-NET loading and alpha2F analysis
|       |-- qe_parsers.py          # QE output parsing functions
|       |-- elements.py            # Element classification and properties
|
|-- data/
|   |-- candidates/                # Generated CIF files
|   |-- ml_predictions/            # Screening results
|   |-- dft_results/               # Quantum ESPRESSO outputs
|   |-- reference_databases/       # Known superconductor databases
|   |-- candidates_table.json      # Unified state tracker
|
|-- paper/
|   |-- manuscript.tex             # Publication manuscript
|   |-- references.bib
|
|-- external/
|   |-- BETE-NET/                  # BEE-NET model weights and inference code
|   |-- q-e-qe-7.4/               # Quantum ESPRESSO binaries
```

## Reproducing the results

### Requirements

- macOS or Linux
- Python 3.11
- ~2 GB disk space for ML model weights
- Quantum ESPRESSO (only for DFT validation stage)

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.3.0 dgl==2.2.0 torchdata==0.8.0
pip install matgl==2.0.6 pymatgen e3nn torch_geometric
```

**Note:** the ML stack requires specific version pinning due to compatibility constraints between DGL and PyTorch. See CLAUDE.md for detailed environment setup and required patches.

### Running

Each pipeline stage is a standalone CLI tool that outputs JSON to stdout. Claude orchestrates them, but they can also be run manually:

```bash
source .venv/bin/activate

# Build a single candidate structure
python -m src.tools.build_structure --prototype A15 --species '{"A":"V","B":"In"}' --output data/candidates/V3In.cif

# Relax with M3GNet
python -m src.tools.relax_m3gnet data/candidates/V3In.cif --output data/candidates/V3In_relaxed.cif

# Screen: formation energy, band gap, Tc
python -m src.tools.predict_eform data/candidates/V3In_relaxed.cif
python -m src.tools.predict_bandgap data/candidates/V3In_relaxed.cif
python -m src.tools.predict_tc data/candidates/V3In_relaxed.cif

# Check novelty against known databases
python -m src.tools.check_novelty --formula "V3In"

# DFT validation (Quantum ESPRESSO)
python -m src.tools.qe_input --cif data/candidates/V3In_relaxed.cif --calc-type vc-relax \
  --pseudo-dir data/pseudopotentials --output data/dft_results/V3In/relax.in
python -m src.tools.qe_run --input data/dft_results/V3In/relax.in \
  --binary external/q-e-qe-7.4/bin/pw.x --ncores 8
python -m src.tools.qe_parse --output data/dft_results/V3In/relax.out --calc-type vc-relax

# Generate publication figures
python src/04_analysis.py
```

The full ML screening of ~500 candidates runs in **under one hour** on an Apple M4 Pro.

## How to read the data

### candidates_table.json

The central data file. Each entry represents one candidate and tracks its progress through every pipeline stage. Key fields:

- `formula` -- chemical composition (e.g., "V3In")
- `prototype` -- crystal structure family (e.g., "A15")
- `is_novel` -- whether the compound is absent from reference databases
- `megnet_eform` -- predicted formation energy (eV/atom; negative = stable)
- `tc_mean`, `tc_std` -- predicted Tc and its uncertainty (K)
- `lambda_mean` -- electron-phonon coupling strength
- `e_above_hull_ev` -- distance from thermodynamic equilibrium (eV/atom; 0 = on the hull)
- `confidence` -- our assessment: "high", "medium", "low", or "disqualified"
- `confidence_reasons` -- why the candidate was rated that way

### CIF files

Crystal structures in Crystallographic Information File format. These can be visualized with VESTA, Mercury, or any crystallography software.

## Methods references

| Tool | What it does | Citation |
|------|-------------|----------|
| M3GNet | Predicts how crystal structures relax | Chen & Ong, Nature Comp. Sci. 2, 718 (2022) |
| MEGNet | Predicts formation energy and band gap | Chen et al., Chem. Mater. 31, 3564 (2019) |
| BEE-NET | Predicts superconducting Tc from crystal structure | Gibson et al., npj Comp. Mater. (2025) |
| Quantum ESPRESSO | First-principles quantum-mechanical calculations | Giannozzi et al., J. Phys.: Condens. Matter 21, 395502 (2009) |
| Allen-Dynes formula | Relates electron-phonon coupling to Tc | Allen & Dynes, Phys. Rev. B 12, 905 (1975) |
| Materials Project | Reference database for phase stability and novelty | Jain et al., APL Mater. 1, 011002 (2013) |

## License

MIT License. See [LICENSE](LICENSE) for details.

## Contact

J. Wisznia -- Independent Researcher
