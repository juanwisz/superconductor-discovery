---
description: Post-screening candidate evaluation — confidence tiers, database cross-referencing, novelty verification
---

# Post-Screening Candidate Review

After ML screening produces shortlisted candidates, every candidate MUST be critically evaluated before proceeding to DFT or paper writing. Do not take BEE-NET Tc predictions at face value.

## Confidence tiers

Assign each candidate one of:

- **High confidence:** Tc within known range for the structure family, chemically reasonable composition, moderate lambda (< 2)
- **Medium confidence:** Novel polymorph of known compound, or Tc somewhat above family range but not absurd
- **Low confidence:** Tc far exceeds family record, extreme lambda, or no precedent for stability

Only high/medium proceed to DFT. Low confidence = "predictions warranting further study" in the paper, no DFT resources.

## For each candidate, assess

1. **Literature sanity check:** Known Tc range for this structure family? (e.g., Heusler record is 4.7K — a 47.5K prediction is a model artifact, not a discovery)
2. **Does this compound/polymorph exist?** Check if composition exists in a different structure type.
3. **Physical plausibility of coupling:** lambda > 3 is unusual, lambda > 5 is almost certainly unphysical.
4. **Synthesis feasibility:** Metastable thin-film phases = OK. Phases that decompose into competing binaries = not OK.

## Key files

- Database checklist: [databases.md](databases.md)
- Known false positives from our pipeline: [known-failures.md](known-failures.md)

## Critical rule

A single embarrassing prediction (claiming novelty for a known compound, or predicting Tc that violates physics) destroys credibility. Verify against multiple independent sources before any results leave this pipeline.
