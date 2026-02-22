"""Crystal structure prototypes for known superconductor families.

Each prototype defines a structure type, its space group, Wyckoff positions,
and lattice parameters. These serve as seeds for elemental substitution.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pymatgen.core import Lattice, Structure


PrototypeName = Literal[
    "A15", "MgB2", "NaCl", "Heusler_L21", "BCC", "Laves_C15", "ThCr2Si2",
]


@dataclass(frozen=True)
class PrototypeSpec:
    """Specification for a crystal structure prototype.

    Attributes:
        name: Human-readable prototype identifier.
        formula_template: Template like 'A3B' where letters mark substitution sites.
        site_labels: Which template letter each atomic site maps to.
        frac_coords: Fractional coordinates for each site.
        lattice_factory: Callable returning a Lattice given scale parameter `a`.
    """

    name: PrototypeName
    formula_template: str
    site_labels: list[str]
    frac_coords: list[list[float]]
    space_group: int
    default_a: float
    default_c: float | None = None

    def build_structure(
        self,
        species_map: dict[str, str],
        a: float | None = None,
        c: float | None = None,
    ) -> Structure:
        """Build a pymatgen Structure from this prototype.

        Args:
            species_map: Maps template letters to element symbols, e.g. {'A': 'Nb', 'B': 'Sn'}.
            a: Lattice parameter a in Angstrom. Uses default if None.
            c: Lattice parameter c in Angstrom (for hexagonal/tetragonal). Uses default if None.

        Returns:
            A pymatgen Structure.

        Raises:
            ValueError: If species_map doesn't cover all template letters.
        """
        required = set(self.site_labels)
        provided = set(species_map.keys())
        if not required.issubset(provided):
            missing = required - provided
            raise ValueError(f"Missing species for sites: {missing}")

        a = a or self.default_a
        c = c or self.default_c
        lattice = _make_lattice(self.name, a, c)
        species = [species_map[label] for label in self.site_labels]
        return Structure(lattice, species, self.frac_coords)


def _make_lattice(name: PrototypeName, a: float, c: float | None) -> Lattice:
    """Create the appropriate lattice for a given prototype."""
    if name in ("A15", "Heusler_L21", "NaCl", "BCC", "Laves_C15"):
        return Lattice.cubic(a)
    if name in ("MgB2",):
        if c is None:
            raise ValueError("Hexagonal prototypes require parameter c")
        return Lattice.hexagonal(a, c)
    if name in ("ThCr2Si2",):
        if c is None:
            raise ValueError("Tetragonal prototypes require parameter c")
        return Lattice.tetragonal(a, c)
    raise ValueError(f"Unknown prototype: {name}")


# --- Prototype definitions ---

A15 = PrototypeSpec(
    name="A15",
    formula_template="A3B",
    site_labels=["B", "A", "A", "A", "B", "A", "A", "A"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.5],
        [0.5, 0.25, 0.0],
        [0.0, 0.5, 0.25],
        [0.5, 0.5, 0.5],
        [0.75, 0.5, 0.0],
        [0.0, 0.75, 0.5],
        [0.5, 0.0, 0.75],
    ],
    space_group=223,
    default_a=5.29,
)

MGB2 = PrototypeSpec(
    name="MgB2",
    formula_template="AB2",
    site_labels=["A", "B", "B"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [1 / 3, 2 / 3, 0.5],
        [2 / 3, 1 / 3, 0.5],
    ],
    space_group=191,
    default_a=3.09,
    default_c=3.52,
)

NACL_TYPE = PrototypeSpec(
    name="NaCl",
    formula_template="AB",
    site_labels=["A", "B", "A", "B", "A", "B", "A", "B"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
    ],
    space_group=225,
    default_a=4.47,
)

THCR2SI2 = PrototypeSpec(
    name="ThCr2Si2",
    formula_template="AB2C2",
    site_labels=["A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.0, 0.5, 0.25],
        [0.5, 0.0, 0.25],
        [0.0, 0.5, 0.75],
        [0.5, 0.0, 0.75],
        [0.0, 0.0, 0.35],
        [0.0, 0.0, 0.65],
        [0.5, 0.5, 0.85],
        [0.5, 0.5, 0.15],
    ],
    space_group=139,
    default_a=3.95,
    default_c=13.21,
)

BCC = PrototypeSpec(
    name="BCC",
    formula_template="A",
    site_labels=["A", "A"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ],
    space_group=229,
    default_a=3.30,
)

LAVES_C15 = PrototypeSpec(
    name="Laves_C15",
    formula_template="AB2",
    site_labels=["A", "A", "B", "B", "B", "B", "B", "B"],
    frac_coords=[
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.625, 0.625, 0.625],
        [0.375, 0.375, 0.625],
        [0.375, 0.625, 0.375],
        [0.625, 0.375, 0.375],
        [0.125, 0.125, 0.125],
        [0.875, 0.875, 0.875],
    ],
    space_group=227,
    default_a=7.07,
)

HEUSLER_L21 = PrototypeSpec(
    name="Heusler_L21",
    formula_template="A2BC",
    site_labels=["A", "A", "A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
    frac_coords=[
        [0.25, 0.25, 0.25],
        [0.75, 0.75, 0.25],
        [0.75, 0.25, 0.75],
        [0.25, 0.75, 0.75],
        [0.25, 0.25, 0.75],
        [0.75, 0.75, 0.75],
        [0.75, 0.25, 0.25],
        [0.25, 0.75, 0.25],
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.5],
        [0.0, 0.5, 0.0],
        [0.5, 0.0, 0.0],
    ],
    space_group=225,
    default_a=6.00,
)

ALL_PROTOTYPES: list[PrototypeSpec] = [
    A15, MGB2, NACL_TYPE, THCR2SI2, BCC, LAVES_C15, HEUSLER_L21,
]
