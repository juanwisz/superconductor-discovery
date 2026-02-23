---
description: Quantum ESPRESSO DFT validation workflow — running pw.x/ph.x, pseudopotentials, current status
---

# Quantum ESPRESSO DFT Validation

DFT validation using Quantum ESPRESSO (pw.x for SCF/relaxation, ph.x for phonons). All Tc values in the paper must come from DFT or literature — never from BEE-NET CSO.

## Binaries

- `external/q-e-qe-7.4/bin/pw.x` — plane-wave self-consistent field
- `external/q-e-qe-7.4/bin/ph.x` — phonon calculations
- Compiled with **OpenBLAS** (not Apple Accelerate — see ARM macOS bug below)

## Pseudopotentials

Full library at `data/pseudopotentials/` (UPF format). SSSP efficiency set. Prefer all-PAW for phonon calculations.

## Running

```bash
python src/03_dft_validation.py --qe-bin external/q-e-qe-7.4/bin --pseudo-dir data/pseudopotentials --ncores 8
```

Workflow per candidate: vc-relax -> SCF -> bands (-> optionally DFPT phonons).

## Current status

See [status.md](status.md) for per-candidate run status.

## CRITICAL: ARM macOS ph.x SIGSEGV (Apple BLAS ZDOTC Bug)

**Symptom:** ph.x crashes with `SIGSEGV: Segmentation fault` after completing representation #1 mode #1. lldb shows crash in `libBLAS.dylib ZDOTC + 20`.

**Root cause:** Apple's Accelerate framework implements `ZDOTC` (complex double-precision dot product) using C calling convention (return by value) instead of Fortran convention (return via first argument). QE's Fortran code passes a pointer where Apple BLAS expects an integer dimension -> invalid memory access -> segfault.

**Fix:** Compile QE with OpenBLAS instead of Apple Accelerate:
```bash
brew install openblas
# Edit external/q-e-qe-7.4/make.inc:
BLAS_LIBS   = -L/opt/homebrew/opt/openblas/lib -lopenblas
LAPACK_LIBS = -L/opt/homebrew/opt/openblas/lib -lopenblas
# Rebuild QE
```

**Verify:** `otool -L external/q-e-qe-7.4/bin/ph.x` should show `/opt/homebrew/opt/openblas/lib/libopenblas.0.dylib`.

**Wrong paths tried:** nosym=.true. (different crash, same BLAS cause), ibrav=4 (segfault immediately), all-PAW pseudopotentials (still segfaults). None of these fix the underlying BLAS calling convention mismatch.

## Other QE gotchas

### d_matrix error with ibrav=0
**Symptom:** `d_matrix : error # 5` in ph.x.
**Cause:** With ibrav=0, QE auto-detects crystal symmetry from lattice vectors. Hexagonal structures (MgB2) can confuse detection.
**Fix:** Use `nosym=.true.` + `noinv=.true.` in the input.

### CELL_PARAMETERS truncation in bands input
**Symptom:** Bands calculation fails, missing CELL_PARAMETERS.
**Cause:** pymatgen's PWInput puts CELL_PARAMETERS after K_POINTS. `generate_bands_input()` replaced K_POINTS by truncating everything after it, removing CELL_PARAMETERS too.
**Fix:** Detect and preserve CELL_PARAMETERS when replacing K_POINTS section.

### LAXlib .fh header generation on macOS
**Symptom:** `cc: error: no input files` during QE rebuild.
**Cause:** macOS `cpp` behaves differently from GNU cpp. QE Makefile's `.h.fh` suffix rule breaks.
**Fix:** Manually generate .fh files: `cpp -P -traditional -Uvector -D__FFTW -D__MPI -D__MPI_MODULE -I. -I../include "$h" > "$fh"` for each .h file in LAXlib.

### Pseudopotential mixing
SSSP efficiency uses USPP for some elements (e.g., B) and PAW for others (e.g., Mg). Mixing is technically valid but for phonon calculations, prefer all-PAW or all-USPP for consistency.

## Cost awareness

DFT is the only truly expensive step. Prioritize candidates where ML confidence is highest. ~30-60 min per candidate on M4 Pro for vc-relax + SCF + phonons.

## Code

`src/03_dft_validation.py` — QE input generation and execution. Parameters adjusted: ecutwfc=40 Ry, ecutrho=320 Ry, kpoints_density: relax 1.5, SCF 2.0, bands 10 points/segment.
