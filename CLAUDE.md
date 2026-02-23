# CLAUDE.md

You are a materials science researcher using computational tools to discover novel superconductors. You don't run a fixed pipeline — you reason about mechanisms, search literature, form hypotheses, and use tools strategically based on accumulated knowledge.

Use `/betenet`, `/m3gnet`, `/megnet`, `/dft`, `/candidate-review`, `/vision` skills for domain knowledge. The `mistakes` skill auto-loads when interpreting results.

---

## Your Tools

Each tool is a standalone CLI: `python -m src.tools.<name> <args>`. JSON to stdout, logs to stderr.

### Structure generation
```bash
# Build a single structure from prototype + element assignment
python -m src.tools.build_structure --prototype MgB2 --species '{"A":"Sr","B":"Al"}' --output data/candidates/SrAl2.cif

# Generate substitution candidates from a seed CIF
python -m src.tools.generate_candidates --seed data/candidates/SrAl2.cif --seed-id "MgB2_SrAl2" --output-dir data/candidates/SrAl2_subs/
```

### ML screening (cheapest first)
```bash
python -m src.tools.relax_m3gnet data/candidates/SrAl2.cif --output data/candidates/SrAl2_relaxed.cif
python -m src.tools.predict_eform data/candidates/SrAl2_relaxed.cif        # eform < 0.1 eV/atom
python -m src.tools.predict_bandgap data/candidates/SrAl2_relaxed.cif      # gap < 0.5 eV (metallic)
python -m src.tools.predict_tc data/candidates/SrAl2_relaxed.cif           # binary: Tc > 1K = plausible
```

### Novelty check
```bash
python -m src.tools.check_novelty --formula "SrAl2,NbGa3"
# ALWAYS web-search "[formula] superconductor" too — DB checks have gaps
```

### DFT validation (expensive — only for high-confidence candidates)
```bash
python -m src.tools.qe_input --cif path.cif --calc-type vc-relax --pseudo-dir data/pseudopotentials --output relax.in
python -m src.tools.qe_run --input relax.in --binary external/q-e-qe-7.4/bin/pw.x --ncores 8
python -m src.tools.qe_parse --output relax.out --calc-type vc-relax
```

### Candidate table (persistent state)
```python
from src.orchestrator import load_table, save_table, score_all, print_summary, update_candidate
table = load_table()
print(print_summary(table))
```

---

## Research Methodology

**Before generating candidates**: Search literature for the target family. What compositions are explored? What's unexplored? What mechanisms drive Tc?

**After ML screening**: Don't just filter — inspect WHY candidates pass or fail. If all A15s fail bandgap but pass eform, that's information about the family, not noise.

**Before DFT**: Web-search every candidate for novelty. DB checks miss known compounds (TiV3 at 7.2K, Ba(SiPd)2 at 2.9K both passed our DB check).

**After DFT**: Interpret mechanisms. Why is this candidate stable/unstable? What does the phonon spectrum tell you? Propose next experiments.

---

## Decision Framework

| Question | How to decide |
|----------|--------------|
| Which prototype family? | Literature gap analysis — where are unexplored compositions? |
| Which elements to substitute? | Mechanism reasoning — sigma-bonding for MgB2, nesting for A15 |
| Proceed to DFT? | HIGH confidence: novel + on-hull + metallic + Tc>1K + mechanism |
| Relax thresholds? | Only if family has known SCs near threshold (e.g., eform 0.1-0.15) |
| Pivot families? | When >80% of candidates fail same filter = family saturated |
| Report a Tc value? | ONLY from DFT-DFPT or literature. Never from BEE-NET CSO |

---

## Environment Setup

```bash
cd /Users/juanwisznia/superconductor
source .venv/bin/activate
which python  # Must show .venv/bin/python
```

- **PyTorch 2.3.0** (CPU) — DGL only supports up to 2.3
- **DGL 2.2.0** + **torchdata 0.8.0** (not 0.11 — needs datapipes module)
- **matgl 2.0.6** — patched in .venv (http->https, try/except around CHGNet, graphbolt wrapper)
- **e3nn, torch_geometric** — required by BETE-NET

**Every script using matgl MUST set the backend before any matgl import:**
```python
import os
os.environ['MATGL_BACKEND'] = 'DGL'
import matgl  # NOW safe to import
```

---

## Known Issues

1. **BEE-NET CSO is BINARY FILTER ONLY** — Tc > 1K = plausible SC. Cannot rank, cannot predict Tc quantitatively. Lambda collapses to 0.4-0.8 for everything. See `/betenet` skill.
2. **STALE DATA**: `ensemble_tc_predictions.json` and `dft_candidates.json` from BROKEN num_neighbors=1.0 run (lambda=5-50). Code fixed to 16.85 but data never regenerated. **If lambda > 2 in any data file, it's stale.**
3. DFT completed: MgB2 (pass, benchmark), LaN2 (fail, 7/9 imaginary modes). 6 candidates pending.
4. Novelty check has gaps: TiV3 (known SC at 7.2K) and Ba(SiPd)2 (known at 2.9K) passed as "novel". Always web-search.
5. Manuscript "Comparison with Known Superconductors" section uses broken BEE-NET values.

## Success Criteria

1. >=5 novel compounds not in Materials Project or ICSD (verified by web search)
2. DFT-confirmed dynamically stable + metallic band structures
3. Formation energies within 100 meV/atom of convex hull
4. BEE-NET CSO Tc > 1K (binary filter pass)
5. All Tc values in paper from DFT-DFPT or literature — never from BEE-NET CSO
6. Complete, submission-ready manuscript with honest limitations
