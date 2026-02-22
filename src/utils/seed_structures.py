"""
Known superconductor seed structures built from crystal prototypes.

Constructs seed structures for elemental substitution without requiring
Materials Project API access. Based on well-characterized superconducting
families: A15 compounds, MgB2-type, NbTi-type, Heusler alloys, borides,
nitrides, and carbides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pymatgen.core import Lattice, Structure

SEED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "seed_structures"


def build_a15_structure(
    a_element: str, b_element: str, a_lattice: float = 5.29
) -> Structure:
    """Build A15 (Cr3Si-type, Pm-3n) structure.

    A3B compound where A occupies 6c sites and B occupies 2a sites.
    Classic examples: Nb3Sn (Tc=18K), Nb3Ge (Tc=23K), V3Si (Tc=17K).

    Args:
        a_element: Element on 6c site (e.g., "Nb").
        b_element: Element on 2a site (e.g., "Sn").
        a_lattice: Lattice parameter in Angstrom.
    """
    lattice = Lattice.cubic(a_lattice)
    # Pm-3n: 2a at (0,0,0), (0.5,0.5,0.5)
    # 6c at (0.25,0,0.5), (0.75,0,0.5), (0.5,0.25,0), (0.5,0.75,0),
    #        (0,0.5,0.25), (0,0.5,0.75)
    species = [b_element, b_element,
               a_element, a_element, a_element,
               a_element, a_element, a_element]
    coords = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.25, 0.0, 0.5],
        [0.75, 0.0, 0.5],
        [0.5, 0.25, 0.0],
        [0.5, 0.75, 0.0],
        [0.0, 0.5, 0.25],
        [0.0, 0.5, 0.75],
    ]
    return Structure(lattice, species, coords)


def build_mgb2_structure(
    metal: str = "Mg", boron: str = "B",
    a: float = 3.086, c: float = 3.524,
) -> Structure:
    """Build MgB2-type (AlB2, P6/mmm) structure.

    Tc(MgB2) = 39K. Layered hexagonal with alternating metal and boron planes.

    Args:
        metal: Metal element on 1a site.
        boron: Light element on 2d sites.
        a: Hexagonal lattice parameter a.
        c: Hexagonal lattice parameter c.
    """
    lattice = Lattice.hexagonal(a, c)
    species = [metal, boron, boron]
    coords = [
        [0.0, 0.0, 0.0],           # 1a: metal
        [1/3, 2/3, 0.5],           # 2d: boron
        [2/3, 1/3, 0.5],           # 2d: boron
    ]
    return Structure(lattice, species, coords)


def build_bcc_structure(
    element: str = "Nb", a: float = 3.3,
) -> Structure:
    """Build BCC structure (Im-3m).

    Many elemental superconductors: Nb (Tc=9.3K), V (Tc=5.4K), Ta (Tc=4.5K).
    """
    lattice = Lattice.cubic(a)
    species = [element, element]
    coords = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ]
    return Structure(lattice, species, coords)


def build_b1_structure(
    metal: str = "Nb", nonmetal: str = "N",
    a: float = 4.39,
) -> Structure:
    """Build B1 (NaCl-type, Fm-3m) structure.

    Transition metal nitrides/carbides: NbN (Tc=16K), NbC (Tc=12K).
    """
    lattice = Lattice.cubic(a)
    species = [metal, metal, metal, metal, nonmetal, nonmetal, nonmetal, nonmetal]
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


def build_heusler_structure(
    x: str = "Ni", y: str = "Ti", z: str = "Sn",
    a: float = 6.0,
) -> Structure:
    """Build full Heusler L21 (Fm-3m) structure X2YZ.

    Some Heusler compounds show superconductivity: e.g., Ni2NbSn.

    Args:
        x: Element on 8c sites.
        y: Element on 4a sites.
        z: Element on 4b sites.
        a: Lattice parameter.
    """
    lattice = Lattice.cubic(a)
    species = [
        y, y, y, y,   # 4a
        z, z, z, z,   # 4b
        x, x, x, x,   # 8c (first half)
        x, x, x, x,   # 8c (second half)
    ]
    coords = [
        # 4a: (0,0,0) + FCC translations
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        # 4b: (0.5,0.5,0.5) + FCC translations
        [0.5, 0.5, 0.5], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0],
        # 8c: (0.25,0.25,0.25) + FCC translations
        [0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.25, 0.75], [0.25, 0.75, 0.75],
        # 8c: (0.75,0.75,0.75) + FCC translations
        [0.75, 0.75, 0.75], [0.25, 0.25, 0.75], [0.25, 0.75, 0.25], [0.75, 0.25, 0.25],
    ]
    return Structure(lattice, species, coords)


def build_laves_c15_structure(
    a_element: str = "Zr", b_element: str = "V",
    a: float = 7.4,
) -> Structure:
    """Build C15 Laves phase (Fd-3m) AB2 structure.

    Some Laves phases are superconducting: ZrV2, HfV2.
    Simplified: 8 A atoms + 16 B atoms in the conventional cell.
    Using primitive cell with 6 atoms (2A + 4B).
    """
    lattice = Lattice.cubic(a)
    species = [
        a_element, a_element,
        a_element, a_element,
        a_element, a_element,
        a_element, a_element,
        b_element, b_element, b_element, b_element,
        b_element, b_element, b_element, b_element,
        b_element, b_element, b_element, b_element,
        b_element, b_element, b_element, b_element,
    ]
    coords = [
        # 8a: diamond sites
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.25, 0.25, 0.25], [0.75, 0.75, 0.25],
        [0.75, 0.25, 0.75], [0.25, 0.75, 0.75],
        # 16d: pyrochlore sites
        [0.625, 0.625, 0.625], [0.375, 0.375, 0.625],
        [0.375, 0.625, 0.375], [0.625, 0.375, 0.375],
        [0.125, 0.125, 0.125], [0.875, 0.875, 0.125],
        [0.875, 0.125, 0.875], [0.125, 0.875, 0.875],
        [0.625, 0.125, 0.125], [0.375, 0.875, 0.125],
        [0.375, 0.125, 0.875], [0.625, 0.875, 0.875],
        [0.125, 0.625, 0.625], [0.875, 0.375, 0.625],
        [0.875, 0.625, 0.375], [0.125, 0.375, 0.375],
    ]
    return Structure(lattice, species, coords)


def generate_all_seeds() -> list[dict]:
    """Generate all seed structures from known superconductor families.

    Returns:
        List of seed dicts with mp_id, formula, structure, metadata.
    """
    seeds = []

    # === A15 compounds (Tc range: 5-23K) ===
    a15_configs = [
        ("Nb", "Sn", 5.29, 18.3),    # Nb3Sn
        ("Nb", "Ge", 5.17, 23.2),    # Nb3Ge
        ("Nb", "Al", 5.19, 18.8),    # Nb3Al
        ("V", "Si", 4.72, 17.1),     # V3Si
        ("V", "Ga", 4.82, 16.8),     # V3Ga
        ("Nb", "Ga", 5.17, 14.5),    # Nb3Ga
        ("V", "Ge", 4.77, 6.0),      # V3Ge
        ("Cr", "Si", 4.56, 0.0),     # Cr3Si (prototype, not SC)
    ]
    for a_el, b_el, a_lat, tc_known in a15_configs:
        struct = build_a15_structure(a_el, b_el, a_lat)
        seeds.append({
            "mp_id": f"A15-{a_el}3{b_el}",
            "formula": struct.composition.reduced_formula,
            "structure": struct.as_dict(),
            "e_above_hull": 0.0,
            "band_gap": 0.0,
            "n_sites": len(struct),
            "space_group": 223,
            "tc_known": tc_known,
            "family": "A15",
        })

    # === MgB2-type (Tc range: 5-39K) ===
    mgb2_configs = [
        ("Mg", "B", 3.086, 3.524, 39.0),
        ("Al", "B", 3.006, 3.252, 0.0),   # prototype
        ("Be", "B", 2.88, 3.28, 0.0),     # hypothetical
        ("Ca", "B", 3.15, 3.62, 0.0),     # hypothetical
    ]
    for metal, light, a, c, tc_known in mgb2_configs:
        struct = build_mgb2_structure(metal, light, a, c)
        seeds.append({
            "mp_id": f"MgB2-{metal}{light}2",
            "formula": struct.composition.reduced_formula,
            "structure": struct.as_dict(),
            "e_above_hull": 0.0,
            "band_gap": 0.0,
            "n_sites": len(struct),
            "space_group": 191,
            "tc_known": tc_known,
            "family": "MgB2-type",
        })

    # === B1 nitrides/carbides (Tc range: 5-16K) ===
    b1_configs = [
        ("Nb", "N", 4.39, 16.0),
        ("Nb", "C", 4.47, 12.0),
        ("V", "N", 4.14, 8.5),
        ("Ti", "N", 4.24, 5.6),
        ("Zr", "N", 4.58, 10.7),
        ("Hf", "N", 4.52, 8.8),
        ("Ta", "N", 4.34, 6.0),
        ("Mo", "C", 4.27, 14.3),
        ("Ta", "C", 4.46, 10.3),
    ]
    for metal, nonmetal, a, tc_known in b1_configs:
        struct = build_b1_structure(metal, nonmetal, a)
        seeds.append({
            "mp_id": f"B1-{metal}{nonmetal}",
            "formula": struct.composition.reduced_formula,
            "structure": struct.as_dict(),
            "e_above_hull": 0.0,
            "band_gap": 0.0,
            "n_sites": len(struct),
            "space_group": 225,
            "tc_known": tc_known,
            "family": "B1-rocksalt",
        })

    # === BCC elements (Tc range: 4-9K) ===
    bcc_configs = [
        ("Nb", 3.30, 9.3),
        ("V", 3.03, 5.4),
        ("Ta", 3.30, 4.5),
    ]
    for el, a, tc_known in bcc_configs:
        struct = build_bcc_structure(el, a)
        seeds.append({
            "mp_id": f"BCC-{el}",
            "formula": el,
            "structure": struct.as_dict(),
            "e_above_hull": 0.0,
            "band_gap": 0.0,
            "n_sites": len(struct),
            "space_group": 229,
            "tc_known": tc_known,
            "family": "BCC-elemental",
        })

    return seeds


def save_seeds(seeds: Optional[list[dict]] = None) -> Path:
    """Generate and save all seed structures."""
    if seeds is None:
        seeds = generate_all_seeds()

    SEED_DIR.mkdir(parents=True, exist_ok=True)
    path = SEED_DIR / "prototype_seeds.json"
    with open(path, "w") as f:
        json.dump(seeds, f, indent=2)

    print(f"Saved {len(seeds)} seed structures to {path}")
    for family in set(s["family"] for s in seeds):
        n = sum(1 for s in seeds if s["family"] == family)
        print(f"  {family}: {n} seeds")

    return path


if __name__ == "__main__":
    save_seeds()
