"""Element substitution utilities for superconductor candidate generation.

Implements the elemental substitution strategy from the BEE-NET paper:
- Identify Wyckoff sites in seed structures
- Substitute elements with neighbors from the periodic table
- Focus on light-element-containing intermetallics
"""
from __future__ import annotations

from typing import Literal

from pymatgen.core import Element

# Light elements that promote superconductivity (from BEE-NET paper)
LIGHT_ELEMENTS: set[str] = {"Li", "Be", "B", "C", "N", "Na", "Mg", "Si", "Ge"}

# Transition metals commonly found in superconductors
TRANSITION_METALS: set[str] = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "La", "Ce", "Pr", "Nd", "Sm", "Gd", "Dy", "Er", "Lu",
}

# Known superconductor structure types (Strukturbericht / Pearson symbols)
A15_PROTOTYPES: list[str] = ["Nb3Sn", "V3Si", "Nb3Ge", "Nb3Al", "Cr3Si"]
MGB2_TYPE: list[str] = ["MgB2", "AlB2"]
HEUSLER_TYPE: list[str] = ["Cu2MnAl", "Ni2MnGa"]
BORIDE_TYPE: list[str] = ["YB6", "LaB6", "ZrB2", "TiB2"]

SubstitutionSet = Literal["neighbors", "same_group", "same_period"]


def get_substitution_elements(
    element: str,
    strategy: SubstitutionSet = "neighbors",
) -> list[str]:
    """Return candidate substitution elements for a given element.

    Args:
        element: Element symbol to find substitutions for.
        strategy: How to select substitution candidates.
            - "neighbors": Elements ±1 in atomic number and same-group neighbors.
            - "same_group": All elements in the same periodic table group.
            - "same_period": All elements in the same period.

    Returns:
        List of element symbols suitable for substitution.
    """
    el = Element(element)
    candidates: list[str] = []

    if strategy == "neighbors":
        z = el.Z
        # Adjacent atomic numbers (±1, ±2)
        for dz in [-2, -1, 1, 2]:
            try:
                neighbor = Element.from_Z(z + dz)
                if neighbor.is_metal or neighbor.is_metalloid:
                    candidates.append(neighbor.symbol)
            except ValueError:
                continue

        # Same group neighbors (±1 period)
        group = el.group
        row = el.row
        for dr in [-1, 1]:
            target_row = row + dr
            for candidate_el in Element:
                if (
                    candidate_el.group == group
                    and candidate_el.row == target_row
                    and (candidate_el.is_metal or candidate_el.is_metalloid)
                ):
                    candidates.append(candidate_el.symbol)

    elif strategy == "same_group":
        group = el.group
        for candidate_el in Element:
            if (
                candidate_el.group == group
                and candidate_el.symbol != element
                and (candidate_el.is_metal or candidate_el.is_metalloid)
            ):
                candidates.append(candidate_el.symbol)

    elif strategy == "same_period":
        row = el.row
        for candidate_el in Element:
            if (
                candidate_el.row == row
                and candidate_el.symbol != element
                and (candidate_el.is_metal or candidate_el.is_metalloid)
            ):
                candidates.append(candidate_el.symbol)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for sym in candidates:
        if sym not in seen and sym != element:
            seen.add(sym)
            unique.append(sym)
    return unique


def has_light_element(formula: str) -> bool:
    """Check if a composition contains at least one light element."""
    from pymatgen.core import Composition

    comp = Composition(formula)
    return any(
        el.symbol in LIGHT_ELEMENTS for el in comp.elements
    )
