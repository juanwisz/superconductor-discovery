"""Utilities for crystal structure generation and manipulation.

Handles elemental substitution on seed superconductor structures
following the BETE-NET methodology (Gibson et al., 2025).
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Optional

from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

logger = logging.getLogger(__name__)

# Light elements that promote strong electron-phonon coupling
LIGHT_ELEMENTS: frozenset[str] = frozenset(
    ["Li", "Be", "B", "C", "N", "Na", "Mg", "Si", "Ge"]
)

# Substitution candidates by group — neighboring elements in the periodic table
# Organized by common metallic element families for superconductor screening
SUBSTITUTION_MAP: dict[str, list[str]] = {
    # Early transition metals (Groups 3-5)
    "Sc": ["Y", "La", "Ti"],
    "Y": ["Sc", "La", "Zr"],
    "La": ["Sc", "Y", "Ce"],
    "Ti": ["Zr", "Hf", "V", "Sc"],
    "Zr": ["Ti", "Hf", "Nb", "Y"],
    "Hf": ["Ti", "Zr", "Ta"],
    "V": ["Nb", "Ta", "Ti", "Cr"],
    "Nb": ["V", "Ta", "Zr", "Mo"],
    "Ta": ["V", "Nb", "Hf", "W"],
    # Mid transition metals (Groups 6-8)
    "Cr": ["Mo", "W", "V", "Mn"],
    "Mo": ["Cr", "W", "Nb", "Tc"],
    "W": ["Cr", "Mo", "Ta", "Re"],
    "Mn": ["Cr", "Fe", "Re"],
    "Re": ["Mn", "W", "Os"],
    "Fe": ["Co", "Mn", "Ru"],
    "Ru": ["Fe", "Os", "Mo"],
    "Os": ["Ru", "Re", "Ir"],
    # Late transition metals (Groups 9-12)
    "Co": ["Rh", "Ir", "Fe", "Ni"],
    "Rh": ["Co", "Ir", "Ru", "Pd"],
    "Ir": ["Co", "Rh", "Os", "Pt"],
    "Ni": ["Pd", "Pt", "Co", "Cu"],
    "Pd": ["Ni", "Pt", "Rh"],
    "Pt": ["Ni", "Pd", "Ir"],
    "Cu": ["Ag", "Au", "Ni", "Zn"],
    "Ag": ["Cu", "Au"],
    "Au": ["Cu", "Ag", "Pt"],
    "Zn": ["Cd", "Cu", "Ga"],
    "Cd": ["Zn", "Hg"],
    # Post-transition metals and metalloids
    "Al": ["Ga", "In"],
    "Ga": ["Al", "In", "Zn"],
    "In": ["Ga", "Tl", "Sn"],
    "Sn": ["Ge", "Pb", "In"],
    "Pb": ["Sn", "Tl", "Bi"],
    "Bi": ["Sb", "Pb"],
    "Sb": ["As", "Bi", "Sn"],
    # Light elements — substitute among themselves
    "Li": ["Na", "Be"],
    "Be": ["Li", "Mg", "B"],
    "B": ["Be", "C", "Al"],
    "C": ["B", "N", "Si"],
    "N": ["C", "B"],
    "Na": ["Li", "K", "Mg"],
    "Mg": ["Be", "Na", "Ca", "Al"],
    "Si": ["C", "Ge", "Al"],
    "Ge": ["Si", "Sn", "Ga"],
}


@dataclass(frozen=True)
class CandidateMaterial:
    """A generated candidate superconductor material."""

    structure: Structure
    formula: str
    parent_mp_id: str
    parent_formula: str
    substitution_description: str
    source_set: int  # 1 = light-element seeds, 2 = non-light-element seeds


def has_light_element(structure: Structure) -> bool:
    """Check if structure contains at least one light element."""
    return any(
        str(el) in LIGHT_ELEMENTS
        for el in structure.composition.elements
    )


def get_wyckoff_groups(
    structure: Structure,
    symprec: float = 0.1,
) -> dict[str, list[int]]:
    """Get Wyckoff position groups for a structure.

    Args:
        structure: Input crystal structure.
        symprec: Symmetry precision for spacegroup analysis.

    Returns:
        Dict mapping Wyckoff letter to list of site indices.
    """
    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        sym_dataset = sga.get_symmetry_dataset()
    except Exception:
        logger.debug("Symmetry analysis failed for %s", structure.formula)
        return {}

    wyckoff_labels = sym_dataset.wyckoffs
    groups: dict[str, list[int]] = {}
    for idx, label in enumerate(wyckoff_labels):
        groups.setdefault(label, []).append(idx)
    return groups


def generate_substitutions(
    structure: Structure,
    mp_id: str,
    max_substitutions_per_site: int = 4,
    source_set: int = 1,
) -> list[CandidateMaterial]:
    """Generate candidate structures by Wyckoff-site elemental substitution.

    For each Wyckoff group containing a non-light element, substitute
    with neighboring elements from SUBSTITUTION_MAP.

    Args:
        structure: Seed crystal structure.
        mp_id: Materials Project ID of seed structure.
        max_substitutions_per_site: Max number of substitution elements per site.
        source_set: 1 for light-element seeds, 2 for non-light-element seeds.

    Returns:
        List of CandidateMaterial objects.
    """
    wyckoff_groups = get_wyckoff_groups(structure)
    if not wyckoff_groups:
        return []

    parent_formula = structure.composition.reduced_formula
    candidates: list[CandidateMaterial] = []

    # Identify substitutable Wyckoff groups
    # For set 1: substitute non-light element sites
    # For set 2: substitute any site
    substitutable: list[tuple[str, str, list[int]]] = []
    for label, site_indices in wyckoff_groups.items():
        element_at_site = str(structure[site_indices[0]].specie)
        if source_set == 1 and element_at_site in LIGHT_ELEMENTS:
            continue  # Keep light elements fixed in set 1
        if element_at_site in SUBSTITUTION_MAP:
            subs = SUBSTITUTION_MAP[element_at_site][:max_substitutions_per_site]
            substitutable.append((label, element_at_site, site_indices))

    # Generate single-site substitutions (most common, lower risk)
    for label, original_el, site_indices in substitutable:
        sub_elements = SUBSTITUTION_MAP.get(original_el, [])[:max_substitutions_per_site]
        for new_el in sub_elements:
            try:
                new_struct = structure.copy()
                for idx in site_indices:
                    new_struct.replace(idx, Element(new_el))

                new_formula = new_struct.composition.reduced_formula
                if new_formula == parent_formula:
                    continue

                candidates.append(
                    CandidateMaterial(
                        structure=new_struct,
                        formula=new_formula,
                        parent_mp_id=mp_id,
                        parent_formula=parent_formula,
                        substitution_description=f"{original_el}→{new_el} at Wyckoff {label}",
                        source_set=source_set,
                    )
                )
            except Exception as e:
                logger.debug(
                    "Substitution %s→%s failed for %s: %s",
                    original_el, new_el, mp_id, e,
                )

    return candidates


def deduplicate_candidates(
    candidates: list[CandidateMaterial],
) -> list[CandidateMaterial]:
    """Remove duplicate candidates based on reduced formula + spacegroup.

    Args:
        candidates: List of candidate materials.

    Returns:
        Deduplicated list.
    """
    seen: set[str] = set()
    unique: list[CandidateMaterial] = []
    for c in candidates:
        try:
            sga = SpacegroupAnalyzer(c.structure, symprec=0.1)
            sg_num = sga.get_space_group_number()
        except Exception:
            sg_num = 0
        key = f"{c.formula}_{sg_num}"
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique
