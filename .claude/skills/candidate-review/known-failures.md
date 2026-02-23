# Known Novelty Check Failures

Our 4-database novelty check (JARVIS, SuperCon2, 3DSC, MP) has gaps. These candidates were flagged as "novel" but are actually known:

| Candidate | Flagged as | Reality | How to catch |
|-----------|-----------|---------|-------------|
| TiV3 | Novel | Known superconductor, Tc = 7.2 K experimental | Web search "TiV3 superconductor" |
| Ba(SiPd)2 | Novel | Known superconductor, Tc = 2.9 K experimental | Web search "BaSiPd2 superconductor" |

## Root cause

The novelty check matches by reduced formula and element sets, but databases may list compounds under different stoichiometries, naming conventions, or structure types. Automated checks alone are insufficient.

## Rule

For EVERY shortlisted candidate, do a manual web search for "[formula] superconductor" and "[formula] critical temperature" before claiming novelty. Never trust the automated check alone.
