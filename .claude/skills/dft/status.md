# DFT Validation Status

**Last updated:** 2026-02-22

## QE Build Status

Compiled at `external/q-e-qe-7.4/bin/pw.x` and `ph.x`. Built with **OpenBLAS** (NOT Apple Accelerate — Apple BLAS has ZDOTC calling convention bug on ARM that causes ph.x SIGSEGV). Verified: `otool -L ph.x` shows libopenblas.

## Completed

| Candidate | Calculation | Result | Notes |
|-----------|------------|--------|-------|
| MgB2 | vc-relax + SCF + bands | PASS | Benchmark compound. Lattice params match experiment. Used to validate the QE setup. |
| LaN2 | vc-relax + phonons | FAIL | 7/9 imaginary phonon modes (up to -1037 cm^-1) = catastrophically dynamically unstable. Not a viable candidate. Was our #1 ML prediction. |

## Pending

| Candidate | Priority | Notes |
|-----------|----------|-------|
| TiV3 | High | Known superconductor (7.2K exp) — good for pipeline validation |
| ScCr3 | Medium | Cr is magnetic — may need spin-polarized treatment |
| Ba(FeSi)2 | Medium | Fe is magnetic — non-BCS? Allen-Dynes may not apply |
| ScV3 | Medium | Near hull, no literature data |
| Ba(SiPd)2 | Low | Known superconductor (2.9K exp) — novelty check missed it |
| V3In | Medium | A15 structure, most physically credible novel prediction |

## Timing estimate

~30-60 min per candidate on M4 Pro for vc-relax + SCF + DFPT phonons at Gamma. Total for all 6: ~3-6 hours.
