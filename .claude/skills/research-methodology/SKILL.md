---
description: Literature-informed superconductor discovery — research loop, hypothesis generation, mechanism reasoning, strategy adaptation
---

# Research Methodology

This skill encodes how to do literature-informed discovery, not just screening.

## The Research Loop

1. **Hypothesize**: "[Elements] in [Structure] because [Mechanism]"
2. **Search**: Check literature for prior work on this composition/family
3. **Generate**: Build structures with `build_structure` / `generate_candidates`
4. **Screen**: Run ML tools (M3GNet → MEGNet eform → MEGNet gap → BEE-NET)
5. **Validate**: DFT for high-confidence candidates only
6. **Adapt**: Update strategy based on what you learned

Every cycle should produce knowledge, not just filtered lists. "All NaCl-type borides fail bandgap" is a finding worth recording.

## Literature Search Protocol

### When to search
- **Before targeting a family**: What compositions are explored? What's the Tc ceiling?
- **Before DFT on any candidate**: Is this compound known? In what structure type?
- **When results surprise**: Unexpectedly high Tc, unexpected stability — what does the field know?
- **When pivoting strategy**: What adjacent families show promise?

### What to search
- `"[formula] superconductor"` — direct hit
- `"[formula] crystal structure"` — is the polymorph known?
- `"[prototype family] superconductor [element]"` — family context
- `"electron-phonon coupling [element1]-[element2]"` — mechanism evidence

### Database priority
1. **Web search** (catches everything, including recent preprints)
2. **SuperCon2/NIMS** (40K experimental entries — ground truth)
3. **3DSC** (41K entries with crystal structures)
4. **JARVIS SuperCon** (1058 DFT entries — lambda values)
5. **Materials Project** (stability, band gaps — not Tc)

### Handling conflicts
- Experimental > DFT always
- Multiple experiments: report the range, cite the most recent
- If DB says "novel" but web search finds it: DB is wrong, web search wins

## Hypothesis Generation

Every candidate should trace to a hypothesis:

**Template**: "[Elements] in [Structure] should superconduct because [Mechanism]"

**Examples**:
- "SrAl2 in MgB2-type should superconduct because Al honeycomb layers support sigma-bonding analogous to B in MgB2"
- "Nb3In in A15 should superconduct because In at the B site preserves the peaked DOS from Nb chains while being heavier than Ge (softer phonons, but still metallic)"
- "ZrRu2 in Laves C15 should superconduct because Zr-Ru is isoelectronic to Hf-V (known SC) with stronger spin-orbit coupling"

Bad hypotheses (no mechanism): "NbTi in BCC because both are superconductors" — this is just element substitution, not reasoning.

## Mechanism Reasoning by Family

| Family | SC Mechanism | What to look for | Red flags |
|--------|-------------|-------------------|-----------|
| A15 | Peaked DOS from 1D chains, conventional BCS | High N(Ef), d-electron metals on chains | Magnetic elements break pairing |
| MgB2-type | Sigma-bonding in honeycomb layer, multi-gap | Light elements (B, C, N) on honeycomb, strong covalent bonds | Heavy atoms suppress phonon frequencies |
| NaCl-type | Strong EPC from light anion, conventional BCS | Transition metal + B/C/N, high phonon frequencies | Large mass mismatch reduces coupling |
| ThCr2Si2 | Unconventional (spin fluctuations), NOT BCS | Fe-pnictide analogs, nesting | Allen-Dynes invalid, BEE-NET unreliable |
| BCC | Simple metallic, weak coupling | High N(Ef) at Fermi level | Tc ceiling ~9K, minimal discovery potential |
| Laves C15 | d-electron hybridization, conventional | A=early TM, B=late TM, DOS near Ef | Magnetic B-site kills SC |
| Heusler L21 | Weak coupling, often magnetic | Non-magnetic compositions | Tc ceiling 4.7K, Allen-Dynes barely applies |

## Anti-patterns (do NOT pursue)

- **Magnetic ground state**: Cr, Mn at sites with high multiplicity → pair-breaking
- **Strong correlations**: f-electron elements (Ce, Sm, Eu) → Kondo/heavy-fermion regime, BCS tools invalid
- **Wide gap insulators**: If MEGNet gap > 1 eV, no amount of doping makes it metallic in this structure
- **Known unstable polymorphs**: If the composition exists but in a different structure type, our polymorph is likely metastable

## Strategy Adaptation

### When a family is saturated
Symptom: >80% of candidates from the same prototype fail the same filter.
Action: Don't keep generating. Analyze WHY they fail. Is it fundamental (family limitation) or fixable (wrong element choices)?

### When results surprise you
Symptom: A candidate you expected to fail passes, or vice versa.
Action: STOP. Investigate. This is more interesting than the screening results.

### When hypotheses fail
Symptom: Your mechanism-based picks perform no better than random substitution.
Action: Question the mechanism. Search for counterexamples. Maybe the mechanism is wrong, or maybe the model can't capture it.

## Cost-Benefit Reasoning

| Resource | Cost | When to use |
|----------|------|-------------|
| Literature search | Free, 30 seconds | Always. Before every decision. |
| ML screening (all 4 tools) | ~2 min per candidate | Broadly. Screen 100s of candidates. |
| DB novelty check | ~1 min per batch | After ML screening, before DFT decisions. |
| Web search novelty | 30 seconds per formula | For every DFT candidate. No exceptions. |
| DFT vc-relax | 1-8 hours per candidate | Only HIGH confidence. Max ~10 candidates. |
| DFT phonons | 4-24 hours per candidate | Only after relax converges + metallic. |

Never run DFT on a candidate you haven't web-searched. Never skip literature search because "the ML looks promising."
