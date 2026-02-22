"""Phase 2a: Generate candidate superconductor structures.

Generates novel candidates via systematic elemental substitution on
known superconductor prototype structures. No external API required.

Two candidate sets (following BETE-NET methodology):
  Set 1: Prototypes with light elements (B, C, N, etc). Substitute
         only non-light element sites with periodic table neighbors.
  Set 2: Transition metal prototypes. Substitute any site.

Usage:
    cd superconductor && python -m src.01_generate_candidates
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from pymatgen.core import Element, Structure

from src.utils.prototypes import ALL_PROTOTYPES, PrototypeSpec
from src.utils.structures import (
    LIGHT_ELEMENTS,
    SUBSTITUTION_MAP,
    CandidateMaterial,
    deduplicate_candidates,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_DIR = PROJECT_ROOT / "data" / "candidates"
SEEDS_DIR = PROJECT_ROOT / "data" / "seed_structures"
LOG_DIR = PROJECT_ROOT / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_DIR / "01_generate_candidates.log")),
    ],
)
logger = logging.getLogger(__name__)

# Seed element assignments for each prototype.
# Multiple concrete instantiations using known superconducting compositions.
SEED_ASSIGNMENTS: dict[str, list[dict[str, str]]] = {
    "A15": [
        {"A": "Nb", "B": "Sn"},   # Nb3Sn, Tc=18K
        {"A": "Nb", "B": "Ge"},   # Nb3Ge, Tc=23K
        {"A": "V", "B": "Si"},    # V3Si, Tc=17K
        {"A": "Nb", "B": "Al"},   # Nb3Al, Tc=19K
        {"A": "V", "B": "Ga"},    # V3Ga, Tc=15K
        {"A": "Nb", "B": "Ga"},   # Nb3Ga, Tc=20K
        {"A": "Cr", "B": "Si"},   # Cr3Si prototype
        {"A": "Mo", "B": "Ge"},
        {"A": "Ta", "B": "Si"},
    ],
    "MgB2": [
        {"A": "Mg", "B": "B"},    # MgB2, Tc=39K
        {"A": "Be", "B": "B"},
        {"A": "Ca", "B": "B"},
        {"A": "Al", "B": "B"},
        {"A": "Sc", "B": "B"},
        {"A": "Ti", "B": "B"},
        {"A": "Zr", "B": "B"},
        {"A": "Li", "B": "B"},
        {"A": "Na", "B": "B"},
    ],
    "NaCl": [
        {"A": "Nb", "B": "N"},    # NbN, Tc=16K
        {"A": "Nb", "B": "C"},    # NbC, Tc=11K
        {"A": "Ti", "B": "N"},    # TiN, Tc=5.6K
        {"A": "Zr", "B": "N"},    # ZrN, Tc=10K
        {"A": "V", "B": "N"},     # VN, Tc=9K
        {"A": "Hf", "B": "N"},
        {"A": "Ta", "B": "C"},
        {"A": "Mo", "B": "C"},
        {"A": "Mo", "B": "N"},
    ],
    "ThCr2Si2": [
        {"A": "Y", "B": "Ni", "C": "B"},    # YNi2B2-type
        {"A": "La", "B": "Ni", "C": "B"},
        {"A": "Lu", "B": "Ni", "C": "B"},
        {"A": "Y", "B": "Pd", "C": "B"},
        {"A": "Ba", "B": "Fe", "C": "As"},  # BaFe2As2 pnictide
        {"A": "Sr", "B": "Fe", "C": "As"},
        {"A": "Ca", "B": "Fe", "C": "As"},
        {"A": "Ba", "B": "Co", "C": "As"},
        {"A": "La", "B": "Fe", "C": "P"},
    ],
    "BCC": [
        {"A": "Nb"},   # Tc=9.3K
        {"A": "V"},    # Tc=5.4K
        {"A": "Ta"},   # Tc=4.5K
        {"A": "Mo"},
    ],
    "Laves_C15": [
        {"A": "Zr", "B": "V"},    # ZrV2, Tc=8.7K
        {"A": "Hf", "B": "V"},    # HfV2, Tc=9.3K
        {"A": "Zr", "B": "Nb"},
        {"A": "Sc", "B": "V"},
        {"A": "Ti", "B": "V"},
        {"A": "Y", "B": "V"},
    ],
    "Heusler_L21": [
        {"A": "Ni", "B": "Mn", "C": "Ga"},
        {"A": "Ni", "B": "Ti", "C": "Sn"},
        {"A": "Cu", "B": "Mn", "C": "Al"},
        {"A": "Pd", "B": "Mn", "C": "Ge"},
        {"A": "Ni", "B": "V", "C": "Al"},
    ],
}


def build_seed_structures() -> list[tuple[str, Structure, int]]:
    """Build concrete seed structures from prototypes.

    Returns:
        List of (seed_id, Structure, source_set) tuples.
    """
    seeds: list[tuple[str, Structure, int]] = []
    proto_map = {p.name: p for p in ALL_PROTOTYPES}

    for proto_name, assignments in SEED_ASSIGNMENTS.items():
        proto = proto_map.get(proto_name)
        if proto is None:
            logger.warning("Prototype %s not found, skipping", proto_name)
            continue

        for species_map in assignments:
            try:
                struct = proto.build_structure(species_map)
                formula = struct.composition.reduced_formula
                elements = {str(el) for el in struct.composition.elements}
                source_set = 1 if elements & LIGHT_ELEMENTS else 2
                seed_id = f"{proto_name}_{formula}"
                seeds.append((seed_id, struct, source_set))
            except Exception as e:
                logger.debug("Failed to build %s with %s: %s", proto_name, species_map, e)

    logger.info("Built %d seed structures from %d prototypes", len(seeds), len(proto_map))
    return seeds


def generate_from_seed(
    seed_id: str,
    structure: Structure,
    source_set: int,
    max_subs_per_site: int = 4,
) -> list[CandidateMaterial]:
    """Generate candidates from a single seed via elemental substitution.

    Args:
        seed_id: Identifier for the seed structure.
        structure: Seed crystal structure.
        source_set: 1 for light-element seeds, 2 for non-light-element seeds.
        max_subs_per_site: Max substitution elements per Wyckoff site.

    Returns:
        List of generated CandidateMaterial objects.
    """
    parent_formula = structure.composition.reduced_formula
    candidates: list[CandidateMaterial] = []
    seen_formulas: set[str] = set()

    element_sites: dict[str, list[int]] = {}
    for i, site in enumerate(structure):
        sym = site.specie.symbol
        element_sites.setdefault(sym, []).append(i)

    for element, site_indices in element_sites.items():
        if source_set == 1 and element in LIGHT_ELEMENTS:
            continue

        subs = SUBSTITUTION_MAP.get(element, [])[:max_subs_per_site]
        for new_el in subs:
            try:
                new_struct = structure.copy()
                for idx in site_indices:
                    new_struct.replace(idx, Element(new_el))

                formula = new_struct.composition.reduced_formula
                if formula in seen_formulas or formula == parent_formula:
                    continue
                seen_formulas.add(formula)

                candidates.append(CandidateMaterial(
                    structure=new_struct,
                    formula=formula,
                    parent_mp_id=seed_id,
                    parent_formula=parent_formula,
                    substitution_description=f"{element}->{new_el}",
                    source_set=source_set,
                ))
            except Exception as e:
                logger.debug("Sub %s->%s failed: %s", element, new_el, e)

    return candidates


def save_candidates(candidates: list[CandidateMaterial], output_path: Path) -> None:
    """Save candidate structures to JSON metadata and CIF files.

    Args:
        candidates: List of candidate materials.
        output_path: Directory to save output.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    metadata = []
    for i, c in enumerate(candidates):
        cif_name = f"candidate_{i:05d}_{c.formula}.cif"
        c.structure.to(filename=str(output_path / cif_name))
        metadata.append({
            "index": i,
            "formula": c.formula,
            "parent_mp_id": c.parent_mp_id,
            "parent_formula": c.parent_formula,
            "substitution": c.substitution_description,
            "source_set": c.source_set,
            "cif_file": cif_name,
            "num_sites": c.structure.num_sites,
        })

    meta_path = output_path / "candidates_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved %d candidates to %s", len(candidates), output_path)


def main() -> None:
    """Run candidate generation pipeline."""
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)

    seeds = build_seed_structures()

    # Save seeds for reproducibility
    for seed_id, struct, _ in seeds:
        struct.to(filename=str(SEEDS_DIR / f"{seed_id}.cif"))

    # Generate candidates from all seeds
    all_candidates: list[CandidateMaterial] = []
    for seed_id, struct, source_set in seeds:
        candidates = generate_from_seed(seed_id, struct, source_set)
        all_candidates.extend(candidates)
        logger.info("  %s: %d candidates", seed_id, len(candidates))

    logger.info("Total raw candidates: %d", len(all_candidates))

    # Deduplicate by formula + spacegroup
    unique = deduplicate_candidates(all_candidates)
    logger.info(
        "After deduplication: %d (removed %d duplicates)",
        len(unique), len(all_candidates) - len(unique),
    )

    save_candidates(unique, CANDIDATES_DIR / "raw")
    logger.info("Phase 2a complete. %d unique candidates generated.", len(unique))


if __name__ == "__main__":
    main()
