# Databases for Cross-Referencing Candidates

Do not assume Materials Project is comprehensive. It is not. Check ALL of the following.

## Databases

| Database | URL | What it has | Access |
|----------|-----|-------------|--------|
| Materials Project | materialsproject.org | Formation energies, known phases, band structures | API |
| ICSD | icsd.products.fiz-karlsruhe.de | Definitive experimental crystal structures. If it's here, it's not novel. | Web (paywalled) |
| AFLOW | aflowlib.org | Computational thermodynamic stability, convex hull distances | API/Web |
| OQMD | oqmd.org | DFT formation energies for ~1M compounds | Web |
| COD | crystallography.net | Open-access experimental structures | Web |
| SuperCon | supercon.nims.go.jp | Known superconductors + Tc values. Most comprehensive SC database. | Web |
| Springer Materials / Pauling File | materials.springer.com | Phase diagrams, known binary/ternary systems | Web |
| arXiv / Google Scholar | arxiv.org / scholar.google.com | Recent preprints not yet indexed in databases | Web search |

## What to verify per candidate

1. **Novelty:** Is this exact composition + structure type reported anywhere? Search all databases, not just MP.
2. **Phase stability:** Does this composition appear in known phase diagrams? Is the predicted structure the ground state or a high-energy polymorph?
3. **Tc context:** What are measured Tc values for related compounds in the same family? Use SuperCon.
4. **Prior predictions:** Has anyone else already predicted this? Search arXiv for the composition.

## Fallback

If you lack API access to a database, use web search. A 30-second search for "[composition] superconductor" catches most known compounds.
