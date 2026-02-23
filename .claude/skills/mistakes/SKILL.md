---
description: Scientific mistakes to avoid — overconfidence traps, validation-before-claims rules
user-invocable: false
---

# Mistakes Log — Do Not Repeat

These are real mistakes from this project's history. A second Claude instance had to call out the first one for being "demasiado optimista" (too optimistic). Learn from this.

## Rule 1: Never claim completion based on LaTeX structure
**What happened:** Claude read manuscript.tex, saw all sections existed with text, said "90% complete" and started polishing prose. The README explicitly said DFT validation was incomplete (2 of 10 done, one failed). The "Results" section reported unvalidated ML predictions with unphysical lambda.

**Rule:** Ask "Are the scientific claims validated?" If not, the paper is 0% complete regardless of how polished the text is.

## Rule 2: Benchmark against knowns BEFORE evaluating novel predictions
**What happened:** Claude called candidates like V3In, TiV3, Ba(FeSi)2 "most promising" based on ML-predicted Tc. But TiV3 is a KNOWN superconductor at 7.2K, predicted at 25.7K (3.6x off). Ba(SiPd)2 is known at 2.9K, predicted at 15.7K (5.4x off). MgB2: predicted 66K vs actual 39K. Nb: predicted 35K vs actual 9.3K.

**Rule:** FIRST benchmark against every known compound. Quantify the systematic bias. THEN interpret novel predictions with the correction factor applied. "V3In predicted at 14.5K" = "~3-7K after correction, if it superconducts at all."

## Rule 3: TODOs and caveats are MORE important than completed work
**What happened:** Claude read 235-line README but glossed over: "Stage 7: DFT validation (in progress)", "Tc is typically overestimated", "Lambda values above ~3 are likely unphysical", "median relative uncertainty ~1.0". Then proceeded as if results were solid.

**Rule:** Read limitations FIRST. If docs say "results are unreliable," address the unreliability, don't polish the manuscript.

## Rule 4: When limitations undermine claims, they ARE the main finding
**What happened:** Claude wrote limitation paragraphs in Discussion acknowledging 2-5x overestimation and lambda=5-50, then kept the Results section as if the numbers were meaningful.

**Rule:** If a model produces physically impossible coupling constants (lambda=5-50, max physical ~2-3), that's the central finding — not a caveat. Reframe around what you actually learned.

## Rule 5: Never trust automated novelty checks alone
**What happened:** TiV3 (known at 7.2K) and Ba(SiPd)2 (known at 2.9K) were flagged "novel" by our 4-database check. A web search would have caught both instantly.

**Rule:** For EVERY shortlisted candidate, web-search "[formula] superconductor" before claiming novelty. The 4-database check has known gaps.

## Full post-mortem

See `memory/mistakes.md` for the complete context of each mistake with exact quotes and the confrontation between two Claude instances.
