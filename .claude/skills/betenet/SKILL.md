---
description: BEE-NET/BETE-NET CSO ensemble Tc prediction — critical parameters, limitations, and usage guidelines
---

# BEE-NET (BETE-NET) CSO Tc Prediction

BEE-NET predicts superconducting Tc from crystal structure alone (CSO = Crystal Structure Only mode) using 50-member ensemble of e3nn equivariant GNNs. Outputs a 51-bin Eliashberg spectral function alpha2F(omega), from which lambda and Tc are derived via Allen-Dynes.

## When to use

- **Binary superconductor/non-superconductor filter** with Tc > 1 K threshold
- Coarse ranking of candidates (relative ordering only, not absolute Tc)

## When NOT to use

- Quantitative Tc prediction (underestimates by 2-8x for multi-component systems)
- Claiming specific Tc values in papers — use DFT or literature instead

## Key files

- Inference params and code patterns: [inference.md](inference.md)
- Benchmark results vs 6 known superconductors: [validation.md](validation.md)
- Training data analysis and limitations: [training-data.md](training-data.md)
- Code: `src/run_pipeline.py` (`screen_betenet_tc()`, `_load_betenet_modules()`)
- Models: `external/BETE-NET/CSO/model_cso_{0-49}.pt`
- Paper: Gibson et al. (2026), npj Computational Materials. Repo: `henniggroup/BETE-NET`

## Pipeline role

Filter 4 (final ML filter). Threshold: Tc > 1 K = plausible superconductor. All surviving candidates need independent Tc estimation via DFT or literature.
