"""Generate seed superconductor structures from known prototypes.

No Materials Project API key required. Creates seed structures
from well-known superconductor types using pymatgen.

Prototype families:
- A15 (Cr3Si-type): Nb3Sn, V3Si, Nb3Ge, Nb3Al
- AlB2-type (MgB2): MgB2 and derivatives
- NaCl-type: NbN, NbC, TiN
- Laves phases: ZrV2, HfV2
- BCC metals: Nb, V, Ta
- Heusler: Ni2MnGa-type
"""
from __future__ import annotations

import json
import logging
import sys
from itertools import product
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from utils.elements import (
    LIGHT_ELEMENTS,
    get_substitution_elements,
    has_light_element,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/01a_generate_seeds.log"),
    ],
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"


def make_a15_structure(a_elem: str, b_elem: str, a: float = 5.29) -> Structure:
    """Create A15 (Cr3Si-type, Pm-3n) structure.

    A15: A3B where A atoms form chains along <100> directions.
    Wyckoff: A at 6c (1/4, 0, 1/2), B at 2a (0, 0, 0).
    Space group 223 (Pm-3n).

    Args:
        a_elem: Element at 6c site (chain-forming, typically Nb/V).
        b_elem: Element at 2a site (typically Sn/Si/Ge).
        a: Lattice parameter in Angstrom.

    Returns:
        A15 crystal structure.
    """
    lattice = Lattice.cubic(a)
    species = [b_elem, b_elem, a_elem, a_elem, a_elem, a_elem, a_elem, a_elem]
    coords = [
        [0.0, 0.0, 0.0],      # 2a
        [0.5, 0.5, 0.5],      # 2a
        [0.25, 0.0, 0.5],     # 6c
        [0.75, 0.0, 0.5],     # 6c
        [0.5, 0.25, 0.0],     # 6c
        [0.5, 0.75, 0.0],     # 6c
        [0.0, 0.5, 0.25],     # 6c
        [0.0, 0.5, 0.75],     # 6c
    ]
    return Structure(lattice, species, coords)


def make_alb2_structure(a_elem: str, b_elem: str, a: float = 3.08, c: float = 3.52) -> Structure:
    """Create AlB2-type (P6/mmm) structure.

    MgB2 is the canonical example. B atoms form honeycomb layers.
    Wyckoff: A at 1a (0,0,0), B at 2d (1/3, 2/3, 1/2).

    Args:
        a_elem: Element at 1a site (typically Mg/Al).
        b_elem: Element at 2d site (typically B).
        a: a lattice parameter.
        c: c lattice parameter.

    Returns:
        AlB2-type crystal structure.
    """
    lattice = Lattice.hexagonal(a, c)
    species = [a_elem, b_elem, b_elem]
    coords = [
        [0.0, 0.0, 0.0],          # 1a
        [1 / 3, 2 / 3, 0.5],      # 2d
        [2 / 3, 1 / 3, 0.5],      # 2d
    ]
    return Structure(lattice, species, coords)


def make_nacl_structure(a_elem: str, b_elem: str, a: float = 4.39) -> Structure:
    """Create NaCl-type (Fm-3m) structure.

    Common for transition metal nitrides/carbides (NbN, NbC, TiN).
    Wyckoff: A at 4a (0,0,0), B at 4b (1/2,1/2,1/2).

    Args:
        a_elem: Element at 4a site (typically Nb/Ti/V).
        b_elem: Element at 4b site (typically N/C).
        a: Lattice parameter.

    Returns:
        NaCl-type crystal structure.
    """
    lattice = Lattice.cubic(a)
    species = [a_elem, a_elem, a_elem, a_elem, b_elem, b_elem, b_elem, b_elem]
    coords = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.5],
        [0.0, 0.5, 0.0],
        [0.5, 0.0, 0.0],
    ]
    return Structure(lattice, species, coords)


def make_laves_c15(a_elem: str, b_elem: str, a: float = 7.44) -> Structure:
    """Create C15 Laves phase (Fd-3m) structure.

    AB2 compound. A at 8a, B at 16d.
    Common superconductors: ZrV2, HfV2.

    Args:
        a_elem: Element at 8a site.
        b_elem: Element at 16d site.
        a: Lattice parameter.

    Returns:
        C15 Laves phase structure (conventional cell too large, use primitive).
    """
    # Use primitive cell (6 atoms instead of 24)
    lattice = Lattice.from_parameters(
        a / np.sqrt(2), a / np.sqrt(2), a / np.sqrt(2),
        60, 60, 60,
    )
    species = [a_elem, a_elem, b_elem, b_elem, b_elem, b_elem]
    coords = [
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.625, 0.625, 0.625],
        [0.625, 0.125, 0.125],
        [0.125, 0.625, 0.125],
        [0.125, 0.125, 0.625],
    ]
    return Structure(lattice, species, coords)


def make_bcc_structure(elem: str, a: float = 3.30) -> Structure:
    """Create BCC structure (Im-3m). Used for elemental superconductors like Nb, V."""
    lattice = Lattice.cubic(a)
    species = [elem, elem]
    coords = [[0, 0, 0], [0.5, 0.5, 0.5]]
    return Structure(lattice, species, coords)


# Seed prototype definitions:
# (name, constructor, kwargs, substitution_sites)
PROTOTYPE_SEEDS: list[dict] = [
    # A15 compounds
    {"name": "Nb3Sn", "type": "A15", "a_elem": "Nb", "b_elem": "Sn", "a": 5.29, "tc_known": 18.3},
    {"name": "V3Si", "type": "A15", "a_elem": "V", "b_elem": "Si", "a": 4.72, "tc_known": 17.1},
    {"name": "Nb3Ge", "type": "A15", "a_elem": "Nb", "b_elem": "Ge", "a": 5.17, "tc_known": 23.2},
    {"name": "Nb3Al", "type": "A15", "a_elem": "Nb", "b_elem": "Al", "a": 5.19, "tc_known": 18.7},
    {"name": "V3Ge", "type": "A15", "a_elem": "V", "b_elem": "Ge", "a": 4.77, "tc_known": 6.0},
    {"name": "Cr3Si", "type": "A15", "a_elem": "Cr", "b_elem": "Si", "a": 4.56, "tc_known": 0.0},
    {"name": "Mo3Si", "type": "A15", "a_elem": "Mo", "b_elem": "Si", "a": 4.89, "tc_known": 1.3},
    {"name": "W3Si", "type": "A15", "a_elem": "W", "b_elem": "Si", "a": 5.04, "tc_known": 0.0},
    # AlB2-type
    {"name": "MgB2", "type": "AlB2", "a_elem": "Mg", "b_elem": "B", "a": 3.08, "c": 3.52, "tc_known": 39.0},
    {"name": "AlB2", "type": "AlB2", "a_elem": "Al", "b_elem": "B", "a": 3.00, "c": 3.25, "tc_known": 0.0},
    {"name": "BeB2", "type": "AlB2", "a_elem": "Be", "b_elem": "B", "a": 2.87, "c": 3.18, "tc_known": 0.0},
    {"name": "TiB2", "type": "AlB2", "a_elem": "Ti", "b_elem": "B", "a": 3.03, "c": 3.23, "tc_known": 0.0},
    {"name": "ZrB2", "type": "AlB2", "a_elem": "Zr", "b_elem": "B", "a": 3.17, "c": 3.53, "tc_known": 5.5},
    {"name": "NbB2", "type": "AlB2", "a_elem": "Nb", "b_elem": "B", "a": 3.11, "c": 3.26, "tc_known": 0.0},
    # NaCl-type transition metal compounds
    {"name": "NbN", "type": "NaCl", "a_elem": "Nb", "b_elem": "N", "a": 4.39, "tc_known": 16.0},
    {"name": "NbC", "type": "NaCl", "a_elem": "Nb", "b_elem": "C", "a": 4.47, "tc_known": 11.1},
    {"name": "TiN", "type": "NaCl", "a_elem": "Ti", "b_elem": "N", "a": 4.24, "tc_known": 5.6},
    {"name": "VN", "type": "NaCl", "a_elem": "V", "b_elem": "N", "a": 4.13, "tc_known": 8.5},
    {"name": "TaC", "type": "NaCl", "a_elem": "Ta", "b_elem": "C", "a": 4.46, "tc_known": 10.3},
    {"name": "MoC", "type": "NaCl", "a_elem": "Mo", "b_elem": "C", "a": 4.28, "tc_known": 14.3},
    {"name": "ZrN", "type": "NaCl", "a_elem": "Zr", "b_elem": "N", "a": 4.58, "tc_known": 10.7},
    {"name": "HfN", "type": "NaCl", "a_elem": "Hf", "b_elem": "N", "a": 4.52, "tc_known": 8.8},
    # Laves phases
    {"name": "ZrV2", "type": "Laves", "a_elem": "Zr", "b_elem": "V", "a": 7.44, "tc_known": 8.8},
    {"name": "HfV2", "type": "Laves", "a_elem": "Hf", "b_elem": "V", "a": 7.38, "tc_known": 9.3},
]


def build_seed_structure(seed: dict) -> Structure:
    """Build a Structure from a seed definition."""
    stype = seed["type"]
    if stype == "A15":
        return make_a15_structure(seed["a_elem"], seed["b_elem"], seed["a"])
    elif stype == "AlB2":
        return make_alb2_structure(
            seed["a_elem"], seed["b_elem"], seed["a"], seed.get("c", 3.5)
        )
    elif stype == "NaCl":
        return make_nacl_structure(seed["a_elem"], seed["b_elem"], seed["a"])
    elif stype == "Laves":
        return make_laves_c15(seed["a_elem"], seed["b_elem"], seed["a"])
    else:
        raise ValueError(f"Unknown structure type: {stype}")


def generate_all_substitutions(
    seeds: list[dict],
    max_subs_per_site: int = 5,
) -> list[dict]:
    """Generate candidates from all seeds via elemental substitution.

    For each seed:
    - Identify unique element sites
    - For non-light-element sites: substitute with periodic table neighbors
    - For light-element sites: keep fixed (they promote superconductivity)
    - Ensure resulting compound has at least one light element
    - Enforce ≤12 atoms per cell

    Returns:
        List of candidate dicts with formula, structure, parentage info.
    """
    all_candidates: list[dict] = []
    seen_formulas: set[str] = set()

    for seed in seeds:
        try:
            parent_struct = build_seed_structure(seed)
        except Exception as exc:
            log.warning("Failed to build %s: %s", seed["name"], exc)
            continue

        parent_formula = parent_struct.composition.reduced_formula

        # Get unique elements and their site indices
        element_sites: dict[str, list[int]] = {}
        for i, site in enumerate(parent_struct):
            sym = site.specie.symbol
            element_sites.setdefault(sym, []).append(i)

        # For each substitutable site, generate candidates
        for orig_elem, indices in element_sites.items():
            if orig_elem in LIGHT_ELEMENTS:
                continue  # Don't substitute light elements

            subs = get_substitution_elements(orig_elem, strategy="neighbors")
            for new_elem in subs[:max_subs_per_site]:
                try:
                    new_struct = parent_struct.copy()
                    for idx in indices:
                        new_struct.replace(idx, Element(new_elem))

                    new_formula = new_struct.composition.reduced_formula

                    # Skip if same as parent
                    if new_formula == parent_formula:
                        continue

                    # Skip if already seen
                    if new_formula in seen_formulas:
                        continue

                    # Must have ≤12 atoms
                    if len(new_struct) > 12:
                        continue

                    seen_formulas.add(new_formula)
                    all_candidates.append({
                        "formula": new_formula,
                        "parent_name": seed["name"],
                        "parent_formula": parent_formula,
                        "parent_mp_id": f"proto-{seed['name']}",
                        "parent_tc": seed.get("tc_known", 0),
                        "structure_type": seed["type"],
                        "substitution": f"{orig_elem}->{new_elem}",
                        "structure": new_struct.as_dict(),
                        "n_atoms": len(new_struct),
                    })
                except Exception as exc:
                    log.debug(
                        "Substitution %s->%s in %s failed: %s",
                        orig_elem, new_elem, seed["name"], exc,
                    )

    return all_candidates


def main() -> None:
    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "seed_structures").mkdir(parents=True, exist_ok=True)

    # Build all seed structures
    log.info("Building %d seed prototype structures...", len(PROTOTYPE_SEEDS))
    seed_data = []
    for seed in PROTOTYPE_SEEDS:
        try:
            struct = build_seed_structure(seed)
            seed_data.append({
                "name": seed["name"],
                "type": seed["type"],
                "formula": struct.composition.reduced_formula,
                "n_atoms": len(struct),
                "tc_known": seed.get("tc_known", 0),
                "structure": struct.as_dict(),
            })
            log.info(
                "  %s (%s): %d atoms, known Tc=%.1fK",
                seed["name"], seed["type"], len(struct),
                seed.get("tc_known", 0),
            )
        except Exception as exc:
            log.warning("Failed to build %s: %s", seed["name"], exc)

    # Save seeds
    seed_path = DATA_DIR / "seed_structures" / "prototype_seeds.json"
    with open(seed_path, "w") as f:
        json.dump(seed_data, f, indent=2, default=str)
    log.info("Saved %d seeds to %s", len(seed_data), seed_path)

    # Generate candidates
    log.info("Generating candidates via elemental substitution...")
    candidates = generate_all_substitutions(PROTOTYPE_SEEDS, max_subs_per_site=5)
    log.info("Generated %d unique candidates", len(candidates))

    # Save candidates
    output_path = CANDIDATES_DIR / "raw_candidates.json"
    with open(output_path, "w") as f:
        json.dump(candidates, f, indent=2, default=str)
    log.info("Saved candidates to %s", output_path)

    # Summary stats
    by_type = {}
    for c in candidates:
        t = c["structure_type"]
        by_type[t] = by_type.get(t, 0) + 1
    log.info("--- Generation Summary ---")
    log.info("Total seeds: %d", len(seed_data))
    log.info("Total candidates: %d", len(candidates))
    for stype, count in sorted(by_type.items()):
        log.info("  %s: %d candidates", stype, count)
    log.info("Sample formulas: %s", [c["formula"] for c in candidates[:15]])


if __name__ == "__main__":
    main()
