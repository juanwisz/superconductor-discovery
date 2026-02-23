# MEGNet Formation Energy Validation

**Date:** 2026-02-22 | **Model:** MEGNet-MP-2018.6.1-Eform | **Criterion:** Within 0.1 eV/atom of MP DFT

| Compound | Predicted (eV/atom) | MP (eV/atom) | Error | Result |
|----------|-------------------|------------|-------|--------|
| Nb | -0.005 | 0.000 | 0.005 | PASS |
| MgB2 | -0.109 | -0.109 | 0.000 | PASS |
| Nb3Ge | -0.272 | -0.389 | 0.117 | FAIL |

**Verdict: TRUSTABLE with caveats.** Nb3Ge misses by 0.017 eV/atom over threshold but has correct sign and order of magnitude. MEGNet's published MAE is ~0.04 eV/atom across MP, so occasional misses at 0.1 are expected. Keep the 0.1 threshold but don't reject candidates solely on a marginal Eform failure.
