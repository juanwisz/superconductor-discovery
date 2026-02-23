---
description: Post-screening candidate evaluation — family Tc ceilings, skepticism protocols, novelty verification
---

# Post-Screening Candidate Review

After ML screening produces shortlisted candidates, every candidate MUST be critically evaluated before proceeding to DFT or paper writing. The default posture is SKEPTICISM, not optimism. A candidate is garbage until proven otherwise.

## The Embarrassment Test (apply to EVERY candidate)

Before writing anything about a candidate, ask: "If a reviewer Google-searches this compound and finds contradicting data, how do I look?"

- If it's a KNOWN superconductor you called "novel" → career damage
- If your predicted Tc is 5x the experimental value → "didn't check the literature"
- If lambda > 3 → "didn't validate their pipeline"
- If it's dynamically unstable → "reported thermodynamic stability as if it implies synthesizability"

## Family Tc Ceilings — HARD LIMITS

Any prediction above these is a model artifact, not a discovery:

| Family | Experimental Tc ceiling | Our threshold | Source |
|--------|------------------------|---------------|--------|
| A15 | 23K (Nb3Ge) | 25K | Most established SC family |
| MgB2-type | 39K (MgB2 itself) | 45K | One anomaly, rest < 10K |
| NaCl-type | 17.3K (NbN) | 20K | Well-studied transition metal nitrides/carbides |
| ThCr2Si2 | 55K (SmFeAsO doped) | 60K | Iron-based, unconventional — Allen-Dynes doesn't apply |
| BCC elemental | 9.3K (Nb) | 12K | Simple metals |
| Laves C15 | ~10K (ZrV2 family) | 12K | Intermetallics |
| Heusler L21 | 4.7K | 6K | Very low ceiling, anything above is model artifact |

**If a prediction exceeds the threshold column, downgrade to LOW confidence immediately.** Don't explain it away — the model is wrong.

## Confidence tiers

### HIGH confidence (proceed to DFT)
- Can articulate a plausible SC mechanism for this composition in this structure
- Tc within known range for the structure family
- Chemically reasonable composition (no exotic oxidation states)
- Lambda < 1.5 (corrected model range: 0.3-0.8)
- Composition NOT flagged in known-failures list
- Web search confirms: no existing synthesis reports in this structure type

### MEDIUM confidence (DFT if resources allow)
- Novel polymorph of composition that exists in different structure
- Tc somewhat above family average but below ceiling
- Contains one mildly concerning element (e.g., Fe in ThCr2Si2 — may need spin-polarized DFT)

### LOW confidence (DO NOT run DFT — mention as "speculative" at best)
- Tc exceeds family ceiling
- Lambda > 2 (even after code fixes)
- Contains magnetic elements (Cr, Mn) with high predicted Tc
- No experimental precedent for stability in this structure type
- Large ensemble uncertainty (Tc_std > Tc_mean)

## Mechanism Reasoning per Family

WHY a family superconducts determines which substitutions are promising:

- **A15 (A3B)**: B-site atoms form 1D chains → peaked DOS at Ef. A-site provides d-electrons. Substitutions that preserve chain geometry + high N(Ef) are promising. Heavy B-site elements (Pb, Bi) may soften phonons too much.
- **MgB2-type (AB2)**: B-site honeycomb layer → sigma-bonding drives EPC. The lighter the B-atom, the higher the phonon frequencies. Al, C, N on honeycomb sites are worth exploring. A-site mainly provides charge transfer.
- **NaCl-type (AB)**: Light anion (B, C, N) provides high-frequency phonon modes. Transition metal cation provides d-electron DOS. Strongest coupling: Nb/V + N/C.
- **ThCr2Si2 (AB2C2)**: Unconventional — spin fluctuations from Fe/Co at B site, pnictogen/chalcogen at C site. Allen-Dynes does NOT apply. BEE-NET is unreliable here.
- **Laves C15 (AB2)**: d-electron hybridization between A (early TM) and B (late TM) sites. Best when both contribute DOS near Ef.

## Strategy Adaptation

### Coverage bias
If your candidate set is 60% A15 and 10% MgB2, you have a search bias, not a finding. Track candidates per family and rebalance.

### Saturation detection
If >20 candidates from one family all fail the same filter, the family is saturated for that element space. Don't generate more — pivot.

### False negative reasoning
When a known superconductor FAILS your pipeline (e.g., MgB2 underpredicted 3.6x by BEE-NET), that tells you the model's blind spot. Other MgB2-type compounds likely have the same underestimate.

## Mandatory checks per candidate

### 0. Literature search (BEFORE everything else)
Search: "[formula] [prototype family] superconductor", "[formula] synthesis"
Know what exists before you run any tool. See `/research-methodology` for full protocol.

### 1. Web search (NOT OPTIONAL)
Search: "[formula] superconductor", "[formula] critical temperature", "[formula] crystal structure"
If ANY result shows it's known → NOT NOVEL. Period.

### 2. Family context
What are measured Tc values for the 3 closest relatives? If the family has never produced Tc > 5K, a 25K prediction is a model failure.

### 3. Magnetic element scan
Does the compound contain Cr, Mn, Fe, Co, Ni? If yes:
- Cr/Mn: almost certainly magnetic ground state → suppress SC. Need spin-polarized DFT to even know if it's paramagnetic.
- Fe in ThCr2Si2: iron-based superconductor family — unconventional pairing, Allen-Dynes doesn't apply. BEE-NET was trained on conventional BCS data.
- Co/Ni: less problematic but still check for magnetism.

### 4. Lambda sanity
- Corrected BEE-NET CSO range: 0.3-0.8 for everything (model can't distinguish)
- If data shows lambda > 2: data is from broken num_neighbors=1.0 run → STALE
- Physical range: 0.3 (weak) to ~2.5 (strongest known, e.g., Pb-Bi alloys)
- Lambda > 3 does not exist in nature for conventional superconductors

### 5. Stability check
- E_hull = 0 does NOT mean it's stable in this structure type (LaN2 lesson)
- Dynamical stability (DFPT phonons) is independent of thermodynamic stability
- A compound can be thermodynamically favorable at a composition but mechanically unstable in a specific crystal arrangement

## Key files

- Database checklist: [databases.md](databases.md)
- Known false positives from our pipeline: [known-failures.md](known-failures.md)

## Red flags that should trigger immediate pause

- You're about to call something "promising" without DFT validation
- You're about to report a specific Tc from BEE-NET CSO as a result
- You're about to say "novel" without a web search
- You're ranking candidates by ML-predicted Tc (the model can't rank — all lambdas are the same)
- A candidate looks "too good" — high Tc, on hull, novel. That's when you should be MOST suspicious.
