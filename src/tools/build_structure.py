"""Build a crystal structure from a prototype and species assignment.

No hardcoded element lists — Claude picks compositions based on
mechanism reasoning and literature search.

Usage:
    python -m src.tools.build_structure --prototype MgB2 --species '{"A":"Sr","B":"Al"}' --output data/candidates/SrAl2.cif
    python -m src.tools.build_structure --prototype A15 --species '{"A":"Nb","B":"In"}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from src.utils.prototypes import ALL_PROTOTYPES

PROTO_MAP = {p.name: p for p in ALL_PROTOTYPES}


def build(prototype: str, species: dict[str, str], output: Path | None = None) -> dict:
    """Build a structure from prototype + species map.

    Args:
        prototype: Prototype name (A15, MgB2, NaCl, ThCr2Si2, BCC, Laves_C15, Heusler_L21).
        species: Maps site labels to element symbols, e.g. {"A": "Nb", "B": "Sn"}.
        output: Path to save CIF. None to skip.

    Returns:
        Dict with formula, prototype, n_atoms, space_group, cif_path.

    Raises:
        ValueError: If prototype unknown or species incomplete.
    """
    proto = PROTO_MAP.get(prototype)
    if proto is None:
        raise ValueError(f"Unknown prototype '{prototype}'. Options: {list(PROTO_MAP)}")

    structure = proto.build_structure(species)
    formula = structure.composition.reduced_formula

    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        sg = sga.get_space_group_number()
    except Exception:
        sg = proto.space_group

    cif_path = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        structure.to(filename=str(output))
        cif_path = str(output)

    return {
        "formula": formula,
        "prototype": prototype,
        "n_atoms": structure.num_sites,
        "space_group": sg,
        "cif_path": cif_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build structure from prototype")
    parser.add_argument("--prototype", required=True, help="Prototype name")
    parser.add_argument("--species", required=True, type=json.loads,
                        help='JSON species map, e.g. \'{"A":"Nb","B":"Sn"}\'')
    parser.add_argument("--output", type=Path, default=None, help="Output CIF path")
    args = parser.parse_args()

    result = build(args.prototype, args.species, output=args.output)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
