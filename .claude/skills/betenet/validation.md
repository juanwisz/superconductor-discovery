# BEE-NET CSO Validation Results

**Date:** 2026-02-22 | **Full report:** `data/tool_validation_report.md`

## Benchmark: 6 known superconductors

| Compound | Structure | Exp Tc (K) | Pred Tc (K) | +/- | Ratio | Exp lambda | Pred lambda | +/- |
|----------|-----------|-----------|------------|-----|-------|-----------|------------|-----|
| Nb | BCC | 9.3 | 9.1 | 7.2 | 0.98 | 1.05 | 0.76 | 0.39 |
| MgB2 | AlB2 | 39.0 | 10.8 | 8.5 | 0.28 | 0.87 | 0.46 | 0.16 |
| Nb3Ge | A15 | 23.0 | 3.9 | 3.8 | 0.17 | 1.70 | 0.51 | 0.22 |
| V3Si | A15 | 17.0 | 7.5 | 5.1 | 0.44 | 1.10 | 0.62 | 0.19 |
| V3Ga | A15 | 14.6 | 5.7 | 3.6 | 0.39 | -- | 0.57 | 0.14 |
| NbN | NaCl | 16.0 | 2.1 | 3.6 | 0.13 | 1.00 | 0.36 | 0.17 |

**Result: 1/6 PASS** (only Nb within 2x of experimental)

## Before vs after bug fixes

| Compound | Before (num_neighbors=1.0) | After (num_neighbors=16.85) | Experimental |
|----------|---------------------------|----------------------------|-------------|
| Nb | Tc=34.6 K, lambda=5.2 | Tc=9.1 K, lambda=0.76 | Tc=9.3, lambda=1.05 |
| MgB2 | Tc=66.3 K, lambda=27.4 | Tc=10.8 K, lambda=0.46 | Tc=39.0, lambda=0.87 |

Bug fixes eliminated unphysical overestimation. Lambda now in correct range (0.3-0.8 vs 5-50 before).

## Analysis

1. **Nb works** (ratio=0.98) — simplest case, single element BCC, in training set.
2. **All binaries/ternaries fail** — Tc underestimated 2-8x. CSO predicts alpha2F from structure alone (no electronic/phonon info). Multi-component coupling depends on band structure near Fermi level — info the model doesn't have.
3. **Large ensemble spread** (std comparable to mean) — model itself is uncertain. Low spread = confident (Nb), high spread = guessing.
4. **Lambda is the core problem** — predicted 0.4-0.8 for all compounds regardless of experimental value (0.87-1.7). Model produces generic "weakly coupled superconductor" alpha2F for unfamiliar structures.

## Verdict: NOT TRUSTABLE for quantitative Tc

Use only as binary filter (Tc > 1 K = plausible superconductor). Do not rank candidates by predicted Tc or report specific Tc values from CSO in papers.
