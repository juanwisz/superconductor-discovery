"""Generate substitution candidates from a seed structure.

Wraps src.utils.structures.generate_substitutions() as a CLI tool.

Usage:
    python -m src.tools.generate_candidates --seed data/candidates/SrAl2.cif --seed-id "MgB2_SrAl2" --output-dir data/candidates/SrAl2_subs/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pymatgen.core import Structure

from src.utils.structures import (
    LIGHT_ELEMENTS,
    deduplicate_candidates,
    generate_substitutions,
)


def generate(
    seed: Path,
    seed_id: str,
    max_subs_per_site: int = 4,
    output_dir: Path | None = None,
) -> dict:
    """Generate candidates by elemental substitution on a seed CIF.

    Args:
        seed: Path to seed CIF file.
        seed_id: Identifier for the seed (e.g. "A15_Nb3Sn").
        max_subs_per_site: Max substitution elements per Wyckoff site.
        output_dir: Directory to save candidate CIFs. None to skip.

    Returns:
        Dict with seed_id, n_candidates, candidates list.
    """
    structure = Structure.from_file(str(seed))
    elements = {str(el) for el in structure.composition.elements}
    source_set = 1 if elements & LIGHT_ELEMENTS else 2

    candidates = generate_substitutions(
        structure, mp_id=seed_id,
        max_substitutions_per_site=max_subs_per_site,
        source_set=source_set,
    )
    candidates = deduplicate_candidates(candidates)

    result_candidates = []
    for i, c in enumerate(candidates):
        entry: dict = {
            "formula": c.formula,
            "substitution": c.substitution_description,
            "n_atoms": c.structure.num_sites,
        }
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            cif_name = f"{seed_id}_{c.formula}.cif"
            cif_path = output_dir / cif_name
            c.structure.to(filename=str(cif_path))
            entry["cif_path"] = str(cif_path)

        result_candidates.append(entry)

    return {
        "seed_id": seed_id,
        "seed_formula": structure.composition.reduced_formula,
        "n_candidates": len(result_candidates),
        "candidates": result_candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate substitution candidates")
    parser.add_argument("--seed", type=Path, required=True, help="Seed CIF file")
    parser.add_argument("--seed-id", required=True, help="Seed identifier")
    parser.add_argument("--max-subs-per-site", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for CIFs")
    args = parser.parse_args()

    result = generate(args.seed, args.seed_id,
                      max_subs_per_site=args.max_subs_per_site,
                      output_dir=args.output_dir)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
