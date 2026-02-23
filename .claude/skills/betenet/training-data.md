# BEE-NET Training Data Analysis

## Dataset overview

- 806 compounds in `external/BETE-NET/database.json`
- Metadata only (no atomic positions) — contains DFT-computed lambda, omega_log, Tc, etc.
- Source: DFT electron-phonon calculations from literature

## Lambda distribution

| Lambda range | Count | Fraction |
|-------------|-------|----------|
| < 0.3 | 317 | 39% |
| 0.3 - 0.5 | 273 | 34% |
| 0.5 - 1.0 | 171 | 21% |
| > 1.0 | 45 | 6% |

Only 45 strong-coupling (lambda > 1.0) compounds in entire DB. Model has very few examples of high-Tc materials to learn from.

## Known compounds in training data

| Compound | In DB? | DB lambda | Exp lambda | Notes |
|----------|--------|-----------|-----------|-------|
| Nb | Yes | ~correct | 1.05 | Good training example |
| MgB2 | Yes | 0.62 | 0.87 | **Wrong** — two-gap problem, DFT underestimates |
| NbN | Yes | 0.40/0.21 | 1.0 | **Wrong** — significant underestimate in DB |
| Nb3Ge | No | -- | ~1.7 | Not in training set |
| V3Si | No | -- | ~1.1 | Not in training set |
| V3Ga | No | -- | -- | Not in training set |

## Key limitations

1. **MgB2 in DB with wrong lambda** — MgB2 has two superconducting gaps (sigma and pi bands). Single-gap DFT gives lambda=0.62 vs experimental 0.87. Model trained on flawed label.
2. **NbN in DB with wrong lambda** — Multiple entries (0.40, 0.21) vs experimental ~1.0. DB value likely from an inaccurate calculation.
3. **A15 compounds absent** — Nb3Ge, V3Si, V3Ga not in training set. Model must extrapolate to this important structure family.
4. **Paper's "MAE 2.5K"** — Evaluated on 80/20 random split of same 806 compounds, not generalization to unseen structure types. Real-world MAE is much higher.
5. **Heavily imbalanced** — 73% of training set has lambda < 0.5. Model defaults to weak coupling for unfamiliar structures.
