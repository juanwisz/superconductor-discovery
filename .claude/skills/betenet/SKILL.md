---
description: BEE-NET/BETE-NET CSO ensemble Tc prediction — critical parameters, limitations, and usage guidelines
---

# BEE-NET (BETE-NET) CSO Tc Prediction

BEE-NET predicts superconducting Tc from crystal structure alone (CSO = Crystal Structure Only mode) using 50-member ensemble of e3nn equivariant GNNs. Outputs a 51-bin Eliashberg spectral function alpha2F(omega), from which lambda and Tc are derived via Allen-Dynes.

## STOP — Read this before touching any BEE-NET output

### The model cannot distinguish weak from strong couplers

After bug fixes, BEE-NET CSO predicts lambda = 0.4-0.8 for ALL compounds, regardless of experimental lambda (which ranges 0.87-1.7 for our benchmarks). It produces a generic "weakly coupled superconductor" spectrum for everything it hasn't seen in training. This means:

- **It CANNOT rank candidates by Tc.** All predictions collapse to the same lambda range.
- **It CANNOT predict Tc quantitatively.** 1/6 benchmarks within 2x of experiment (Nb only — the simplest case, in training set).
- **It CAN detect non-superconductors** (Tc < 1K → probably not a superconductor). That's it.

### Known benchmark results (CORRECTED, num_neighbors=16.85)

| Compound | Exp Tc | Pred Tc | Ratio | Verdict |
|----------|--------|---------|-------|---------|
| Nb | 9.3K | 9.1K | 0.98 | PASS — in training set, trivial |
| MgB2 | 39K | 10.8K | 0.28 | FAIL — 3.6x underestimate |
| Nb3Ge | 23K | 3.9K | 0.17 | FAIL — 6x underestimate |
| V3Si | 17K | 7.5K | 0.44 | FAIL — 2.3x underestimate |
| V3Ga | 14.6K | 5.7K | 0.39 | FAIL — 2.6x underestimate |
| NbN | 16K | 2.1K | 0.13 | FAIL — 8x underestimate |

After fixing bugs, the model UNDERESTIMATES (not overestimates) for multi-component systems. 73% of training data has lambda < 0.5, so it defaults to weak coupling for unfamiliar structures.

### CRITICAL: Stale data detection

The data files may contain results from the BROKEN run (num_neighbors=1.0). Quick test:

| Check | Broken (1.0) | Fixed (16.85) |
|-------|-------------|---------------|
| Nb lambda | ~5.2 | ~0.76 |
| MgB2 lambda | ~27.4 | ~0.46 |
| Any lambda > 2 | YES — broken | Shouldn't happen |

**If ensemble_tc_predictions.json shows lambda > 2 for ANY compound, the data is stale and must be regenerated.** Do NOT use it. Do NOT put it in the manuscript.

## When to use

- **Binary superconductor/non-superconductor filter** with Tc > 1 K threshold
- That's it. Nothing else. Not ranking. Not quantitative Tc.

## When NOT to use

- Quantitative Tc prediction — it doesn't work for multi-component systems
- Ranking candidates by predicted Tc — all lambdas cluster in same range
- Claiming specific Tc values in papers — use DFT-DFPT or literature
- Comparing candidates across structural families — bias is family-dependent

## Key files

- Inference params, bugs, and code patterns: [inference.md](inference.md)
- Benchmark results vs 6 known superconductors: [validation.md](validation.md)
- Training data analysis and limitations: [training-data.md](training-data.md)
- Code: `src/utils/betenet_bridge.py` (shared library), `src/tools/predict_tc.py` (CLI tool)
- Models: `external/BETE-NET/CSO/model_cso_{0-49}.pt`
- Paper: Gibson et al. (2026), npj Computational Materials. Repo: `henniggroup/BETE-NET`

## Pipeline role

Filter 4 (final ML filter). Threshold: Tc > 1 K = plausible superconductor. All surviving candidates need independent Tc estimation via DFT-DFPT or literature. BEE-NET numbers NEVER appear as results in the paper — only as screening filter statistics.
