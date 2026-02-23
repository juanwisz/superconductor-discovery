---
description: MEGNet formation energy and band gap prediction — models, bugs, and validation
---

# MEGNet Prediction Models

Two MEGNet models used in the pipeline:

1. **Formation energy** — `MEGNet-MP-2018.6.1-Eform` (threshold: < 0.1 eV/atom)
2. **Band gap** — `MEGNet-MP-2019.4.1-BandGap-mfi` (threshold: < 0.5 eV for metallic)

## Pipeline role

- Filter 2: Formation energy (thermodynamic stability)
- Filter 3: Band gap (must be metallic for conventional superconductivity)

## Key files

- Eform validation: [eform-validation.md](eform-validation.md)
- BandGap MFI model bug: [bandgap-bug.md](bandgap-bug.md)
- Code: `src/run_pipeline.py` (`screen_megnet_eform()`, `screen_megnet_bandgap()`)

## Setup

Same as M3GNet — requires `MATGL_BACKEND=DGL` before import.

## Verdict

Both models **TRUSTABLE**. Eform has published MAE ~0.04 eV/atom; marginal misses at 0.1 threshold are expected. BandGap correctly identifies all known superconductors as metals.
