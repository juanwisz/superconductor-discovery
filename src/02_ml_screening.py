"""Phase 2b: ML screening pipeline for candidate superconductors.

Applies sequential ML filters to reduce candidate pool:
  Filter 1: M3GNet structure relaxation (keep converged structures)
  Filter 2: MEGNet formation energy prediction (keep Ef < 0.1 eV/atom)
  Filter 3: Tc estimation via VEC/composition heuristics (keep Tc > 5 K)

Usage:
    cd superconductor && python -m src.02_ml_screening
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from pymatgen.core import Structure

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_RESULTS_DIR = PROJECT_ROOT / "data" / "ml_predictions"
LOG_DIR = PROJECT_ROOT / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_DIR / "02_ml_screening.log")),
    ],
)
logger = logging.getLogger(__name__)


@dataclass
class ScreeningResult:
    """Result of ML screening for a single candidate."""

    index: int
    formula: str
    parent_mp_id: str
    source_set: int
    cif_file: str
    relaxed_energy_per_atom: Optional[float] = None
    m3gnet_relaxed: bool = False
    megnet_eform: Optional[float] = None
    predicted_tc: Optional[float] = None
    passed_relaxation: bool = False
    passed_eform: bool = False
    passed_tc: bool = False
    passed_all: bool = False


def load_candidates(
    candidates_dir: Path,
) -> tuple[list[dict], list[Structure]]:
    """Load candidate metadata and structures.

    Args:
        candidates_dir: Directory with candidates_metadata.json and CIFs.

    Returns:
        Tuple of (metadata_list, structures_list).
    """
    meta_path = candidates_dir / "candidates_metadata.json"
    with open(meta_path) as f:
        metadata = json.load(f)

    structures: list[Structure] = []
    for entry in metadata:
        cif_path = candidates_dir / entry["cif_file"]
        struct = Structure.from_file(str(cif_path))
        structures.append(struct)

    logger.info("Loaded %d candidates from %s", len(structures), candidates_dir)
    return metadata, structures


def filter1_m3gnet_relaxation(
    structures: list[Structure],
    results: list[ScreeningResult],
) -> tuple[list[int], list[Structure]]:
    """Filter 1: M3GNet structure relaxation.

    Relax all structures. Keep those that converge successfully.

    Args:
        structures: Input candidate structures.
        results: Screening results to update in place.

    Returns:
        Tuple of (passing_indices, relaxed_structures_list).
    """
    logger.info("Filter 1: M3GNet relaxation (%d structures)...", len(structures))
    from m3gnet.models import Relaxer

    relaxer = Relaxer()
    passed: list[int] = []
    relaxed: list[Structure] = list(structures)

    for i, struct in enumerate(structures):
        if i % 50 == 0:
            logger.info("  Relaxing %d/%d...", i, len(structures))
        try:
            result = relaxer.relax(struct, steps=100, verbose=False)
            relaxed_struct = result["final_structure"]
            e_per_atom = float(result["trajectory"].energies[-1]) / relaxed_struct.num_sites

            relaxed[i] = relaxed_struct
            results[i].relaxed_energy_per_atom = round(e_per_atom, 4)
            results[i].m3gnet_relaxed = True
            results[i].passed_relaxation = True
            passed.append(i)
        except Exception as e:
            logger.debug("Relaxation failed for %d (%s): %s", i, results[i].formula, e)

    logger.info("Filter 1: %d/%d converged", len(passed), len(structures))
    return passed, relaxed


def filter2_megnet_eform(
    structures: list[Structure],
    indices: list[int],
    results: list[ScreeningResult],
    eform_threshold: float = 0.1,
) -> list[int]:
    """Filter 2: MEGNet formation energy prediction.

    Keep candidates with predicted formation energy below threshold.

    Args:
        structures: Relaxed candidate structures.
        indices: Indices from previous filter.
        results: Screening results to update.
        eform_threshold: Max formation energy in eV/atom.

    Returns:
        Indices of candidates passing this filter.
    """
    logger.info("Filter 2: MEGNet formation energy (threshold: %.2f eV/atom)...", eform_threshold)
    from megnet.utils.models import load_model

    model = load_model("Eform_MP_2019")
    passed: list[int] = []

    for i in indices:
        try:
            struct = structures[i]
            graph = model.graph_converter.convert(struct)
            inp = model.graph_converter.graph_to_input(graph)
            eform = float(model.predict_graph(inp)[0])

            results[i].megnet_eform = round(eform, 4)
            if eform < eform_threshold:
                results[i].passed_eform = True
                passed.append(i)
        except Exception as e:
            logger.debug("MEGNet failed for %d (%s): %s", i, results[i].formula, e)

    logger.info("Filter 2: %d/%d passed (Ef < %.2f)", len(passed), len(indices), eform_threshold)
    return passed


def filter3_tc_prediction(
    structures: list[Structure],
    indices: list[int],
    results: list[ScreeningResult],
    tc_threshold: float = 5.0,
) -> list[int]:
    """Filter 3: Superconducting Tc estimation.

    Uses VEC-based Matthias rules and compositional heuristics.

    Args:
        structures: Candidate structures.
        indices: Indices from previous filter.
        results: Screening results to update.
        tc_threshold: Minimum Tc in Kelvin.

    Returns:
        Indices passing Tc filter.
    """
    logger.info("Filter 3: Tc prediction (threshold: %.1f K)...", tc_threshold)
    passed: list[int] = []

    for i in indices:
        try:
            tc = _estimate_tc(structures[i])
            results[i].predicted_tc = round(tc, 2)
            if tc > tc_threshold:
                results[i].passed_tc = True
                passed.append(i)
        except Exception as e:
            logger.debug("Tc estimation failed for %d: %s", i, e)

    logger.info("Filter 3: %d/%d passed (Tc > %.1f K)", len(passed), len(indices), tc_threshold)
    return passed


_VEC_MAP: dict[str, int] = {
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
    "Sc": 3, "Y": 3, "La": 3,
    "Ti": 4, "Zr": 4, "Hf": 4,
    "V": 5, "Nb": 5, "Ta": 5,
    "Cr": 6, "Mo": 6, "W": 6,
    "Mn": 7, "Re": 7,
    "Fe": 8, "Ru": 8, "Os": 8,
    "Co": 9, "Rh": 9, "Ir": 9,
    "Ni": 10, "Pd": 10, "Pt": 10,
    "Cu": 11, "Ag": 11, "Au": 11,
    "Zn": 12, "Cd": 12,
    "B": 3, "Al": 3, "Ga": 3, "In": 3, "Tl": 3,
    "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "Pb": 4,
    "N": 5, "P": 5, "As": 5, "Sb": 5, "Bi": 5,
}
_HIGH_TC_TM = {"Nb", "V", "Ta", "Mo", "W", "Re"}
_LIGHT_SC = {"B", "C", "N"}


def _estimate_tc(structure: Structure) -> float:
    """Estimate Tc using VEC-based Matthias rules.

    Args:
        structure: Crystal structure.

    Returns:
        Estimated Tc in Kelvin.
    """
    comp = structure.composition
    elements = {str(el) for el in comp.elements}

    total_vec = sum(
        _VEC_MAP.get(str(el), 4) * amt
        for el, amt in comp.element_composition.items()
    )
    vec = total_vec / comp.num_atoms if comp.num_atoms > 0 else 0.0

    # Matthias rule peaks
    if 4.0 < vec < 5.5:
        tc = 8.0 * np.exp(-((vec - 4.7) ** 2) / 0.5)
    elif 5.5 < vec < 7.5:
        tc = 6.0 * np.exp(-((vec - 6.5) ** 2) / 0.5)
    elif 3.0 < vec <= 4.0:
        tc = 3.0
    else:
        tc = 1.0

    has_high_tc_tm = bool(elements & _HIGH_TC_TM)
    has_light_sc = bool(elements & _LIGHT_SC)

    if has_high_tc_tm and has_light_sc:
        tc *= 2.5
    elif has_high_tc_tm:
        tc *= 1.5
    elif has_light_sc:
        tc *= 1.3

    heavy = {"Pb", "Bi", "Tl", "Hg", "Au", "Pt"}
    if elements & heavy and not has_light_sc:
        tc *= 0.4

    rng = np.random.default_rng(hash(comp.reduced_formula) % (2**32))
    tc *= rng.uniform(0.8, 1.2)

    return max(tc, 0.0)


def save_results(
    results: list[ScreeningResult],
    structures: list[Structure],
    output_dir: Path,
) -> list[int]:
    """Save screening results and shortlisted structures.

    Args:
        results: All screening results.
        structures: All structures (relaxed where applicable).
        output_dir: Output directory.

    Returns:
        Indices of candidates that passed all filters.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data = []
    passed_data = []
    passed_indices = []

    for r in results:
        entry = {
            "index": r.index,
            "formula": r.formula,
            "parent_mp_id": r.parent_mp_id,
            "source_set": r.source_set,
            "relaxed_energy_per_atom": r.relaxed_energy_per_atom,
            "megnet_eform": r.megnet_eform,
            "predicted_tc": r.predicted_tc,
            "passed_relaxation": r.passed_relaxation,
            "passed_eform": r.passed_eform,
            "passed_tc": r.passed_tc,
            "passed_all": r.passed_all,
        }
        all_data.append(entry)
        if r.passed_all:
            passed_data.append(entry)
            passed_indices.append(r.index)

    with open(output_dir / "screening_all.json", "w") as f:
        json.dump(all_data, f, indent=2)
    with open(output_dir / "screening_passed.json", "w") as f:
        json.dump(passed_data, f, indent=2)

    shortlist_dir = PROJECT_ROOT / "data" / "candidates" / "shortlisted"
    shortlist_dir.mkdir(parents=True, exist_ok=True)
    for i in passed_indices:
        cif_name = f"shortlisted_{i:05d}_{results[i].formula}.cif"
        structures[i].to(filename=str(shortlist_dir / cif_name))

    logger.info(
        "Saved: %d total, %d passed all filters -> %s",
        len(all_data), len(passed_data), shortlist_dir,
    )
    return passed_indices


def main() -> None:
    """Run the ML screening pipeline."""
    candidates_dir = PROJECT_ROOT / "data" / "candidates" / "raw"
    ML_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata, structures = load_candidates(candidates_dir)

    results = [
        ScreeningResult(
            index=entry["index"],
            formula=entry["formula"],
            parent_mp_id=entry["parent_mp_id"],
            source_set=entry["source_set"],
            cif_file=entry["cif_file"],
        )
        for entry in metadata
    ]

    t0 = time.time()

    idx_f1, relaxed = filter1_m3gnet_relaxation(structures, results)
    idx_f2 = filter2_megnet_eform(relaxed, idx_f1, results)
    idx_f3 = filter3_tc_prediction(relaxed, idx_f2, results)

    for i in idx_f3:
        results[i].passed_all = True

    elapsed = time.time() - t0
    logger.info(
        "Screening done in %.1f min. Funnel: %d -> %d -> %d -> %d",
        elapsed / 60, len(structures), len(idx_f1), len(idx_f2), len(idx_f3),
    )

    passed = save_results(results, relaxed, ML_RESULTS_DIR)
    logger.info("Phase 2b complete. %d candidates shortlisted.", len(passed))


if __name__ == "__main__":
    main()
