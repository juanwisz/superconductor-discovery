"""Superconductor discovery pipeline orchestrator.

Maintains a unified candidate table, filters cheaply before spending DFT compute,
and lets Claude make informed resource allocation decisions.

Usage::

    from src.orchestrator import load_table, save_table, score_all, print_summary
    table = load_table()
    table = score_all(table)
    print(print_summary(table))
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

os.environ.setdefault("MATGL_BACKEND", "DGL")

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLE_PATH = PROJECT_ROOT / "data" / "candidates_table.json"

StageStatus = Literal["pending", "running", "completed", "failed", "skipped"]
ConfidenceTier = Literal["high", "medium", "low", "disqualified", "validation", "unscored"]


@dataclass
class Candidate:
    """A single candidate material tracked through the discovery pipeline."""

    # Identity (immutable after creation)
    id: str
    formula: str
    prototype: str
    species_map: dict[str, str]
    cif_path: str  # relative to project root

    # Stage tracking — each: pending | running | completed | failed | skipped
    stage_novelty: StageStatus = "pending"
    stage_stability: StageStatus = "pending"
    stage_m3gnet: StageStatus = "pending"
    stage_megnet: StageStatus = "pending"
    stage_betenet: StageStatus = "pending"
    stage_plausibility: StageStatus = "pending"
    stage_dft_relax: StageStatus = "pending"
    stage_dft_scf: StageStatus = "pending"
    stage_dft_bands: StageStatus = "pending"
    stage_dft_phonon: StageStatus = "pending"

    # Stage 0: Novelty
    is_novel: Optional[bool] = None
    db_matches: list[str] = field(default_factory=list)
    max_known_tc_k: Optional[float] = None

    # Stage 1: Stability (MP convex hull)
    e_above_hull_ev: Optional[float] = None
    is_stable_mp: Optional[bool] = None
    competing_phases: list[str] = field(default_factory=list)

    # Stage 2: M3GNet relaxation
    m3gnet_energy_per_atom: Optional[float] = None
    relaxed_cif_path: Optional[str] = None

    # Stage 3: MEGNet
    megnet_eform: Optional[float] = None
    megnet_bandgap: Optional[float] = None

    # Stage 4: BETE-NET ensemble
    tc_mean: Optional[float] = None
    tc_std: Optional[float] = None
    lambda_mean: Optional[float] = None
    lambda_std: Optional[float] = None
    omega_log_mean: Optional[float] = None
    tc_rel_uncertainty: Optional[float] = None

    # Stage 5: Plausibility
    plausibility_flags: list[str] = field(default_factory=list)
    family_tc_range: Optional[str] = None

    # Stage 6-9: DFT
    dft_dir: Optional[str] = None
    dft_is_metallic: Optional[bool] = None
    dft_band_gap_ev: Optional[float] = None
    dft_fermi_energy_ev: Optional[float] = None
    dft_phonon_freqs_cm1: Optional[list[float]] = None
    dft_has_imaginary: Optional[bool] = None
    dft_relaxed_energy_ry: Optional[float] = None

    # Confidence & priority
    confidence: ConfidenceTier = "unscored"
    confidence_reasons: list[str] = field(default_factory=list)
    priority_score: float = 0.0
    recommended_action: str = "run_novelty"

    # Annotations (structured comments — scientists + Claude)
    annotations: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Table I/O
# ---------------------------------------------------------------------------

def load_table(path: Optional[Path] = None) -> list[Candidate]:
    """Load candidate table from JSON. Returns empty list if file doesn't exist."""
    p = path or TABLE_PATH
    if not p.exists():
        log.warning("No table at %s — returning empty list", p)
        return []
    with open(p) as f:
        raw = json.load(f)
    valid_fields = {f_name for f_name in Candidate.__dataclass_fields__}
    return [Candidate(**{k: v for k, v in entry.items() if k in valid_fields})
            for entry in raw]


def save_table(candidates: list[Candidate], path: Optional[Path] = None) -> None:
    """Atomically save candidate table to JSON (write to tmp, then rename)."""
    p = path or TABLE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(c) for c in candidates]
    fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, str(p))
    except BaseException:
        os.unlink(tmp_path)
        raise


def _find_candidate(table: list[Candidate], formula: str) -> Optional[Candidate]:
    """Find a candidate by formula (first match)."""
    for c in table:
        if c.formula == formula:
            return c
    return None
