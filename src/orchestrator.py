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


# ---------------------------------------------------------------------------
# Constants for scoring / plausibility
# ---------------------------------------------------------------------------

REFERENCE_DATABASES: list[dict[str, str]] = [
    {"name": "JARVIS-SuperCon-3D", "path": "data/reference_databases/jarvis_supercon_3d.json"},
    {"name": "SuperCon2-NIMS", "path": "data/reference_databases/supercon2.csv"},
    {"name": "3DSC", "path": "data/reference_databases/3DSC_MP.csv"},
    {"name": "Materials-Project", "path": "data/reference_databases/materials_project.json"},
]

FAMILY_TC_RANGES: dict[str, tuple[float, float]] = {
    "A15": (6, 23), "MgB2": (5, 39), "NaCl": (5, 18),
    "ThCr2Si2": (2, 56), "BCC": (0.5, 9.3),
    "Laves_C15": (1, 10), "Heusler_L21": (0.5, 5),
}

MAGNETIC_ELEMENTS = frozenset({"Cr", "Mn", "Fe", "Co", "Ni"})


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

def score_confidence(c: Candidate) -> tuple[ConfidenceTier, list[str], float]:
    """Score a single candidate's confidence tier.

    Returns:
        (tier, reasons, numeric_score).
    """
    reasons: list[str] = []
    score = 50.0

    # Known superconductor → validation benchmark, not discovery
    if c.is_novel is False and c.max_known_tc_k and c.max_known_tc_k > 5:
        reasons.append(f"known SC: Tc={c.max_known_tc_k:.1f}K")
        return "validation", reasons, 0.0

    if c.is_novel:
        score += 20

    if c.e_above_hull_ev is not None:
        if c.e_above_hull_ev == 0:
            score += 15
        elif c.e_above_hull_ev < 0.05:
            score += 10
        elif c.e_above_hull_ev > 0.2:
            reasons.append(f"high e_hull={c.e_above_hull_ev:.3f}")
            score -= 30

    if c.prototype in ("ThCr2Si2", "Heusler_L21"):
        reasons.append(f"{c.prototype}: likely non-BCS, Allen-Dynes invalid")
        score -= 25

    if c.lambda_mean is not None and c.lambda_mean > 3.0:
        reasons.append(f"unphysical lambda={c.lambda_mean:.1f}")
        score -= 20
    elif c.lambda_mean is not None and c.lambda_mean > 2.0:
        reasons.append(f"high lambda={c.lambda_mean:.1f}")
        score -= 10

    if c.tc_rel_uncertainty is not None and c.tc_rel_uncertainty > 1.0:
        reasons.append(f"unreliable: rel_unc={c.tc_rel_uncertainty:.0%}")
        score -= 15

    elements = set(c.species_map.values())
    mag_overlap = elements & MAGNETIC_ELEMENTS
    if mag_overlap:
        reasons.append(f"magnetic: {mag_overlap}")
        score -= 20

    if c.tc_mean and c.prototype in FAMILY_TC_RANGES:
        _, hi = FAMILY_TC_RANGES[c.prototype]
        if c.tc_mean > hi * 1.5:
            reasons.append(f"Tc={c.tc_mean:.0f}K exceeds {c.prototype} range (~{hi}K)")
            score -= 15

    if score >= 60:
        tier: ConfidenceTier = "high"
    elif score >= 35:
        tier = "medium"
    else:
        tier = "low"
    return tier, reasons, max(0.0, score)


def _recommend_action(c: Candidate) -> str:
    """Determine next recommended action for a candidate."""
    stages = [
        ("stage_novelty", "run_novelty"), ("stage_stability", "run_stability"),
        ("stage_m3gnet", "run_m3gnet"), ("stage_megnet", "run_megnet"),
        ("stage_betenet", "run_betenet"), ("stage_plausibility", "run_plausibility"),
        ("stage_dft_relax", "run_dft_relax"), ("stage_dft_scf", "run_dft_scf"),
        ("stage_dft_bands", "run_dft_bands"), ("stage_dft_phonon", "run_dft_phonon"),
    ]
    for attr, action in stages:
        status = getattr(c, attr)
        if status == "pending":
            return action
        if status in ("failed", "skipped"):
            return "done"
    return "done"


def score_all(table: list[Candidate]) -> list[Candidate]:
    """Score every candidate, update confidence fields, and save to disk."""
    for c in table:
        tier, reasons, score = score_confidence(c)
        c.confidence = tier
        c.confidence_reasons = reasons
        c.priority_score = score
        c.recommended_action = _recommend_action(c)
    save_table(table)
    return table


def get_dft_queue(table: list[Candidate]) -> list[Candidate]:
    """Candidates ready for DFT, sorted by priority (highest first).

    Excludes disqualified, validation, low-confidence, and unscored candidates.
    Only includes those with all ML stages completed.
    """
    ready = [c for c in table
             if c.confidence in ("high", "medium")
             and c.stage_plausibility == "completed"
             and c.stage_dft_relax not in ("completed", "running")]
    return sorted(ready, key=lambda c: c.priority_score, reverse=True)


# ---------------------------------------------------------------------------
# Summary / display
# ---------------------------------------------------------------------------

def get_summary(table: list[Candidate]) -> dict:
    """Structured summary for API/frontend consumption."""
    by_stage: dict[str, int] = {}
    for attr in ["stage_novelty", "stage_m3gnet", "stage_megnet",
                 "stage_betenet", "stage_plausibility", "stage_dft_relax"]:
        by_stage[attr] = sum(1 for c in table if getattr(c, attr) == "completed")

    by_confidence: dict[str, int] = {}
    for c in table:
        by_confidence[c.confidence] = by_confidence.get(c.confidence, 0) + 1

    by_prototype: dict[str, int] = {}
    for c in table:
        by_prototype[c.prototype] = by_prototype.get(c.prototype, 0) + 1

    queue = get_dft_queue(table)
    return {
        "total": len(table),
        "by_stage": by_stage,
        "by_confidence": by_confidence,
        "by_prototype": by_prototype,
        "dft_queue": [{"id": c.id, "formula": c.formula, "score": c.priority_score}
                      for c in queue[:10]],
    }


def print_summary(table: list[Candidate]) -> str:
    """Human-readable summary table for terminal display."""
    s = get_summary(table)
    lines = [f"=== Candidate Table: {s['total']} candidates ===", "", "By prototype:"]
    for proto, count in sorted(s["by_prototype"].items()):
        lines.append(f"  {proto:15s} {count:4d}")
    lines += ["", "By confidence:"]
    for tier, count in sorted(s["by_confidence"].items()):
        lines.append(f"  {tier:15s} {count:4d}")
    lines += ["", "Stage completion:"]
    for stage, count in s["by_stage"].items():
        lines.append(f"  {stage.replace('stage_', ''):15s} {count:4d}/{s['total']}")
    if s["dft_queue"]:
        lines += ["", "DFT queue (top 10):"]
        for e in s["dft_queue"]:
            lines.append(f"  {e['formula']:15s} score={e['score']:.0f}")
    return "\n".join(lines)


def print_candidate(table: list[Candidate], formula: str) -> str:
    """Detailed view of a single candidate."""
    c = _find_candidate(table, formula)
    if c is None:
        return f"Candidate '{formula}' not found."
    lines = [
        f"=== {c.id} ({c.formula}) ===",
        f"Prototype:    {c.prototype}",
        f"Species map:  {c.species_map}",
        f"Confidence:   {c.confidence} (score={c.priority_score:.0f})",
        f"Next action:  {c.recommended_action}",
    ]
    if c.confidence_reasons:
        lines.append(f"Reasons:      {', '.join(c.confidence_reasons)}")
    lines.append("\n--- Stages ---")
    for attr in [a for a in Candidate.__dataclass_fields__ if a.startswith("stage_")]:
        lines.append(f"  {attr.replace('stage_', ''):15s} {getattr(c, attr)}")
    lines.append("\n--- Results ---")
    if c.is_novel is not None:
        lines.append(f"  Novel:          {c.is_novel} (max Tc={c.max_known_tc_k}K)")
    if c.e_above_hull_ev is not None:
        lines.append(f"  E above hull:   {c.e_above_hull_ev:.4f} eV/atom")
    if c.m3gnet_energy_per_atom is not None:
        lines.append(f"  M3GNet E/atom:  {c.m3gnet_energy_per_atom:.4f} eV")
    if c.megnet_eform is not None:
        lines.append(f"  MEGNet Eform:   {c.megnet_eform:.4f} eV/atom")
    if c.megnet_bandgap is not None:
        lines.append(f"  MEGNet gap:     {c.megnet_bandgap:.4f} eV")
    if c.tc_mean is not None:
        lines.append(f"  Tc (BETE-NET):  {c.tc_mean:.1f} +/- {c.tc_std:.1f} K")
        lines.append(f"  Lambda:         {c.lambda_mean:.2f} +/- {c.lambda_std:.2f}")
    if c.dft_is_metallic is not None:
        lines.append(f"  DFT metallic:   {c.dft_is_metallic}")
    if c.dft_has_imaginary is not None:
        lines.append(f"  DFT imaginary:  {c.dft_has_imaginary}")
    if c.plausibility_flags:
        lines.append("\n--- Plausibility Flags ---")
        for flag in c.plausibility_flags:
            lines.append(f"  ! {flag}")
    if c.annotations:
        lines.append("\n--- Annotations ---")
        for ann in c.annotations:
            lines.append(f"  [{ann.get('author', '?')}] {ann.get('text', '')}")
    return "\n".join(lines)


def add_annotation(
    table: list[Candidate], formula: str, text: str,
    author: str = "claude", field_name: str = "general", ann_type: str = "comment",
) -> list[Candidate]:
    """Append a structured annotation to a candidate and save."""
    from datetime import datetime, timezone
    c = _find_candidate(table, formula)
    if c is None:
        raise ValueError(f"Candidate '{formula}' not found")
    c.annotations.append({
        "author": author, "timestamp": datetime.now(timezone.utc).isoformat(),
        "field": field_name, "text": text, "type": ann_type,
    })
    save_table(table)
    return table


# ---------------------------------------------------------------------------
# Stage runners — ML pipeline (wrap existing functions)
# ---------------------------------------------------------------------------

def run_novelty_check(table: list[Candidate]) -> list[Candidate]:
    """Stage 0: Check all pending candidates against reference databases.

    Known superconductors are tagged ``confidence="validation"`` but NOT skipped.
    """
    from src.check_novelty import check_novelty

    pending = [c for c in table if c.stage_novelty == "pending"]
    if not pending:
        log.info("Novelty: no pending candidates")
        return table

    log.info("Novelty check: %d candidates", len(pending))
    reports = check_novelty([c.formula for c in pending])
    report_map = {r.formula: r for r in reports}

    for c in pending:
        r = report_map.get(c.formula)
        if r is None:
            c.stage_novelty = "failed"
            continue
        c.is_novel = r.is_novel
        c.max_known_tc_k = r.max_known_tc
        c.db_matches = [
            f"{m.database}:{m.entry_id} Tc={m.tc_k}K" for m in r.matches[:10]
        ]
        c.stage_novelty = "completed"

    save_table(table)
    log.info("Novelty: %d novel, %d known",
             sum(1 for c in pending if c.is_novel),
             sum(1 for c in pending if c.is_novel is False))
    return table


def run_stability_check(table: list[Candidate]) -> list[Candidate]:
    """Stage 1: Convex hull stability from cached data.

    Reads ``data/ml_predictions/convex_hull_analysis.json``.
    Candidates with e_above_hull > 0.2 eV/atom skip all ML stages.
    """
    hull_path = PROJECT_ROOT / "data" / "ml_predictions" / "convex_hull_analysis.json"
    if not hull_path.exists():
        log.warning("No convex_hull_analysis.json — skipping stability check")
        return table

    with open(hull_path) as f:
        hull_map = {e["formula"]: e for e in json.load(f)}

    pending = [c for c in table if c.stage_stability == "pending"
               and c.stage_novelty == "completed"]
    for c in pending:
        entry = hull_map.get(c.formula)
        if entry:
            c.e_above_hull_ev = entry.get("e_above_hull")
            c.is_stable_mp = (c.e_above_hull_ev is not None and c.e_above_hull_ev < 0.05)
        c.stage_stability = "completed"
        if c.e_above_hull_ev is not None and c.e_above_hull_ev > 0.2:
            for s in ("stage_m3gnet", "stage_megnet", "stage_betenet", "stage_plausibility"):
                setattr(c, s, "skipped")

    save_table(table)
    log.info("Stability: %d checked", len(pending))
    return table


def run_m3gnet(table: list[Candidate]) -> list[Candidate]:
    """Stage 2: M3GNet relaxation. Saves relaxed CIFs."""
    from pymatgen.core import Structure
    from src.run_pipeline import relax_m3gnet

    pending = [c for c in table if c.stage_m3gnet == "pending"
               and c.stage_stability == "completed"]
    if not pending:
        log.info("M3GNet: no pending candidates")
        return table

    log.info("M3GNet relaxation: %d candidates", len(pending))
    cand_dicts = []
    for c in pending:
        cif = PROJECT_ROOT / c.cif_path
        if not cif.exists():
            c.stage_m3gnet = "failed"
            continue
        struct = Structure.from_file(str(cif))
        cand_dicts.append({"structure": struct, "formula": c.formula,
                           "prototype": c.prototype, "species_map": c.species_map,
                           "n_atoms": struct.num_sites, "_candidate": c})

    relaxed = relax_m3gnet(cand_dicts)
    relaxed_dir = PROJECT_ROOT / "data" / "candidates" / "relaxed"
    relaxed_dir.mkdir(parents=True, exist_ok=True)

    for d in relaxed:
        c = d["_candidate"]
        c.m3gnet_energy_per_atom = d["e_per_atom"]
        cif_name = f"{c.formula}_relaxed.cif"
        d["relaxed_structure"].to(filename=str(relaxed_dir / cif_name))
        c.relaxed_cif_path = f"data/candidates/relaxed/{cif_name}"
        c.stage_m3gnet = "completed"

    for c in pending:
        if c.stage_m3gnet == "pending":
            c.stage_m3gnet = "failed"
            for s in ("stage_megnet", "stage_betenet", "stage_plausibility"):
                setattr(c, s, "skipped")

    save_table(table)
    log.info("M3GNet: %d/%d relaxed", len(relaxed), len(pending))
    return table


def run_megnet(table: list[Candidate]) -> list[Candidate]:
    """Stage 3: MEGNet formation energy + band gap.

    Candidates with eform > 0.1 or bandgap > 0.5 eV skip BETE-NET.
    """
    from pymatgen.core import Structure
    from src.run_pipeline import screen_megnet_bandgap, screen_megnet_eform

    pending = [c for c in table if c.stage_megnet == "pending"
               and c.stage_m3gnet == "completed"]
    if not pending:
        log.info("MEGNet: no pending candidates")
        return table

    log.info("MEGNet screening: %d candidates", len(pending))
    cand_dicts = []
    for c in pending:
        cif = PROJECT_ROOT / (c.relaxed_cif_path or c.cif_path)
        struct = Structure.from_file(str(cif))
        cand_dicts.append({"structure": struct, "relaxed_structure": struct,
                           "formula": c.formula, "n_atoms": struct.num_sites,
                           "_candidate": c})

    # Get all results (high thresholds = no filtering)
    eform_results = screen_megnet_eform(cand_dicts, threshold=999.0)
    for d in eform_results:
        d["_candidate"].megnet_eform = d.get("eform_per_atom")

    gap_results = screen_megnet_bandgap(eform_results, max_gap=999.0)
    for d in gap_results:
        d["_candidate"].megnet_bandgap = d.get("bandgap_ev")

    for c in pending:
        c.stage_megnet = "completed"
        skip = ((c.megnet_eform is not None and c.megnet_eform > 0.1)
                or (c.megnet_bandgap is not None and c.megnet_bandgap > 0.5))
        if skip:
            c.stage_betenet = "skipped"
            c.stage_plausibility = "skipped"

    save_table(table)
    log.info("MEGNet: %d screened", len(pending))
    return table


def run_betenet(table: list[Candidate]) -> list[Candidate]:
    """Stage 4: BETE-NET CSO ensemble Tc prediction.

    Runs full 50-model ensemble. Candidates with tc_mean < 5K skip plausibility.
    Flags lambda > 3 and relative uncertainty > 100%.
    """
    from pymatgen.core import Structure
    from src.run_pipeline import _load_betenet_ensemble, _predict_tc_single

    import copy
    import numpy as np

    pending = [c for c in table if c.stage_betenet == "pending"
               and c.stage_megnet == "completed"]
    if not pending:
        log.info("BETE-NET: no pending candidates")
        return table

    log.info("BETE-NET Tc prediction: %d candidates", len(pending))
    models = _load_betenet_ensemble()
    log.info("  Loaded %d ensemble models", len(models))

    for i, c in enumerate(pending):
        if i % 20 == 0:
            log.info("  BETE-NET: %d/%d", i, len(pending))
        cif = PROJECT_ROOT / (c.relaxed_cif_path or c.cif_path)
        struct = Structure.from_file(str(cif))

        # Run full ensemble for per-model statistics
        from src.run_pipeline import (
            _load_betenet_modules, _alpha2f_to_tc, FREQ_BINS_MEV,
        )
        _load_betenet_modules()
        from src.run_pipeline import _betenet_data_mod
        from pymatgen.io.ase import AseAtomsAdaptor
        import torch

        atoms = AseAtomsAdaptor.get_atoms(struct)

        class _Entry:
            def __init__(self, a):
                self.structure = a
                self.target = np.zeros(len(FREQ_BINS_MEV))

        try:
            data = _betenet_data_mod.build_data(
                _Entry(atoms), r_max=4.0, embed_ph_dos=False, embed_e_dos=False)
            if data.batch is None:
                data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
        except Exception:
            c.stage_betenet = "failed"
            c.stage_plausibility = "skipped"
            continue

        tc_values, lam_values, wlog_values = [], [], []
        with torch.no_grad():
            for model in models:
                try:
                    data_copy = copy.deepcopy(data)
                    out = model(data_copy).squeeze().numpy()
                    result = _alpha2f_to_tc(out)
                    tc_values.append(result["tc_K"])
                    lam_values.append(result["lambda"])
                    wlog_values.append(result["omega_log_K"])
                except Exception:
                    pass

        if not tc_values:
            c.stage_betenet = "failed"
            c.stage_plausibility = "skipped"
            continue

        c.tc_mean = float(np.mean(tc_values))
        c.tc_std = float(np.std(tc_values))
        c.lambda_mean = float(np.mean(lam_values))
        c.lambda_std = float(np.std(lam_values))
        c.omega_log_mean = float(np.mean(wlog_values))
        c.tc_rel_uncertainty = c.tc_std / c.tc_mean if c.tc_mean > 0 else None
        c.stage_betenet = "completed"

        if c.tc_mean < 5.0:
            c.stage_plausibility = "skipped"

    save_table(table)
    log.info("BETE-NET: %d completed", sum(1 for c in pending if c.stage_betenet == "completed"))
    return table


def run_plausibility(table: list[Candidate]) -> list[Candidate]:
    """Stage 5: Domain-rule plausibility checks.

    Flags: non-BCS families, unphysical lambda, magnetic elements,
    Tc exceeding family record, high ensemble uncertainty.
    """
    pending = [c for c in table if c.stage_plausibility == "pending"
               and c.stage_betenet == "completed"]
    if not pending:
        log.info("Plausibility: no pending candidates")
        return table

    for c in pending:
        flags: list[str] = []

        if c.prototype in ("ThCr2Si2", "Heusler_L21"):
            flags.append(f"{c.prototype}: non-BCS family, Allen-Dynes may be invalid")

        if c.lambda_mean is not None and c.lambda_mean > 3.0:
            flags.append(f"lambda={c.lambda_mean:.1f} > 3 (likely unphysical)")

        elements = set(c.species_map.values())
        mag = elements & MAGNETIC_ELEMENTS
        if mag:
            flags.append(f"magnetic elements: {mag} (pair-breaking)")

        if c.tc_mean and c.prototype in FAMILY_TC_RANGES:
            lo, hi = FAMILY_TC_RANGES[c.prototype]
            c.family_tc_range = f"{c.prototype}: {lo}-{hi}K"
            if c.tc_mean > hi * 1.5:
                flags.append(f"Tc={c.tc_mean:.0f}K >> family record ~{hi}K")

        if c.tc_rel_uncertainty is not None and c.tc_rel_uncertainty > 1.0:
            flags.append(f"ensemble rel. uncertainty {c.tc_rel_uncertainty:.0%}")

        c.plausibility_flags = flags
        c.stage_plausibility = "completed"

    save_table(table)
    log.info("Plausibility: %d checked, %d with flags",
             len(pending), sum(1 for c in pending if c.plausibility_flags))
    return table


# ---------------------------------------------------------------------------
# Stage runners — DFT (single-candidate, Claude decides)
# ---------------------------------------------------------------------------

def _dft_setup(table: list[Candidate], formula: str, prereq_stage: str,
               target_stage: str, pseudo_dir: str = "data/pseudopotentials"):
    """Common DFT runner setup: find candidate, validate prereqs, resolve paths."""
    dft_mod = __import__("src.03_dft_validation", fromlist=["_"])
    c = _find_candidate(table, formula)
    if c is None:
        raise ValueError(f"Candidate '{formula}' not in table")
    if getattr(c, prereq_stage) != "completed":
        raise ValueError(f"{formula}: {prereq_stage} not completed")
    setattr(c, target_stage, "running")
    save_table(table)
    calc_dir = PROJECT_ROOT / "data" / "dft_results" / formula
    calc_dir.mkdir(parents=True, exist_ok=True)
    pp = Path(pseudo_dir) if Path(pseudo_dir).is_absolute() else PROJECT_ROOT / pseudo_dir
    return c, dft_mod, calc_dir, pp, dft_mod.discover_pseudopotentials(pp)


def _dft_get_relaxed(c: Candidate, dft_mod, calc_dir: Path):
    """Get relaxed structure from relax.out or fall back to CIF."""
    from pymatgen.core import Structure
    relax_out = calc_dir / "relax.out"
    if relax_out.exists():
        s = dft_mod.parse_relaxed_structure(relax_out.read_text(), calc_dir)
        if s is not None:
            return s
    return Structure.from_file(str(PROJECT_ROOT / (c.relaxed_cif_path or c.cif_path)))


def run_dft_relax(
    table: list[Candidate], formula: str,
    qe_bin: str = "pw.x", pseudo_dir: str = "data/pseudopotentials", ncores: int = 8,
) -> list[Candidate]:
    """Stage 6: QE vc-relax. Preserves tmp/pwscf.save/ for SCF reuse."""
    from pymatgen.core import Structure
    c, dft, calc_dir, pp, pm = _dft_setup(
        table, formula, "stage_plausibility", "stage_dft_relax", pseudo_dir)
    c.dft_dir = f"data/dft_results/{formula}"
    cif = PROJECT_ROOT / (c.relaxed_cif_path or c.cif_path)
    struct = Structure.from_file(str(cif))
    try:
        inp = dft.generate_relax_input(struct, pp, pm)
        ok, out = dft.run_qe_calculation(inp, calc_dir, "relax.in", qe_bin, ncores, timeout=7200)
        if ok:
            c.dft_relaxed_energy_ry = dft.parse_relax_output(out).get("final_energy")
            c.stage_dft_relax = "completed"
        else:
            c.stage_dft_relax = "failed"
            for s in ("stage_dft_scf", "stage_dft_bands", "stage_dft_phonon"):
                setattr(c, s, "skipped")
    except Exception as e:
        log.error("DFT relax failed for %s: %s", formula, e)
        c.stage_dft_relax = "failed"
    save_table(table)
    return table


def run_dft_scf(
    table: list[Candidate], formula: str,
    qe_bin: str = "pw.x", pseudo_dir: str = "data/pseudopotentials", ncores: int = 8,
) -> list[Candidate]:
    """Stage 7: QE SCF on relaxed structure. Reuses tmp/ from relax."""
    c, dft, calc_dir, pp, pm = _dft_setup(
        table, formula, "stage_dft_relax", "stage_dft_scf", pseudo_dir)
    relaxed = _dft_get_relaxed(c, dft, calc_dir)
    try:
        inp = dft.generate_scf_input(relaxed, pp, pm)
        ok, _ = dft.run_qe_calculation(inp, calc_dir, "scf.in", qe_bin, ncores, timeout=3600)
        c.stage_dft_scf = "completed" if ok else "failed"
    except Exception as e:
        log.error("DFT SCF failed for %s: %s", formula, e)
        c.stage_dft_scf = "failed"
    save_table(table)
    return table


def run_dft_bands(
    table: list[Candidate], formula: str,
    qe_bin: str = "pw.x", pseudo_dir: str = "data/pseudopotentials", ncores: int = 8,
) -> list[Candidate]:
    """Stage 8: QE bands calculation. Determines metallicity."""
    c, dft, calc_dir, pp, pm = _dft_setup(
        table, formula, "stage_dft_scf", "stage_dft_bands", pseudo_dir)
    relaxed = _dft_get_relaxed(c, dft, calc_dir)
    try:
        inp = dft.generate_bands_input(relaxed, pp, pm)
        ok, out = dft.run_qe_calculation(inp, calc_dir, "bands.in", qe_bin, ncores, timeout=3600)
        if ok:
            parsed = dft.parse_bands_output(out)
            c.dft_is_metallic = parsed.get("is_metallic")
            c.dft_band_gap_ev = parsed.get("band_gap")
            c.dft_fermi_energy_ev = parsed.get("fermi_energy")
        c.stage_dft_bands = "completed" if ok else "failed"
    except Exception as e:
        log.error("DFT bands failed for %s: %s", formula, e)
        c.stage_dft_bands = "failed"
    save_table(table)
    return table


def run_dft_phonon(
    table: list[Candidate], formula: str,
    ph_bin: str = "ph.x", ncores: int = 8, qgrid: tuple[int, int, int] = (2, 2, 2),
) -> list[Candidate]:
    """Stage 9: DFPT phonon calculation. Checks dynamic stability."""
    c, dft, calc_dir, _, _ = _dft_setup(
        table, formula, "stage_dft_scf", "stage_dft_phonon")
    try:
        ok, _ = dft.run_phonon_calculation(
            calc_dir, ph_bin, ncores, nq1=qgrid[0], nq2=qgrid[1], nq3=qgrid[2])
        if ok:
            parsed = dft.parse_phonon_output(calc_dir)
            c.dft_phonon_freqs_cm1 = parsed.get("all_freqs")
            c.dft_has_imaginary = parsed.get("has_imaginary")
        c.stage_dft_phonon = "completed" if ok else "failed"
    except Exception as e:
        log.error("DFT phonon failed for %s: %s", formula, e)
        c.stage_dft_phonon = "failed"
    save_table(table)
    return table


# ---------------------------------------------------------------------------
# Bootstrap — build table from existing pipeline outputs
# ---------------------------------------------------------------------------

def _load_json_map(path: Path, key: str = "formula",
                   wrapper_key: Optional[str] = None) -> dict[str, dict]:
    """Load a JSON file into a dict keyed by ``key``. Returns empty dict if missing."""
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    if wrapper_key:
        data = data.get(wrapper_key, [])
    return {e[key]: e for e in data}


def init_table_from_existing() -> list[Candidate]:
    """Bootstrap candidates_table.json from all existing pipeline JSON files."""
    data_dir = PROJECT_ROOT / "data"
    ml_dir = data_dir / "ml_predictions"

    with open(ml_dir / "screening_all.json") as f:
        screening = json.load(f)

    ensemble_map = _load_json_map(ml_dir / "ensemble_tc_predictions.json")
    hull_map = _load_json_map(ml_dir / "convex_hull_analysis.json")
    novelty_map = _load_json_map(
        data_dir / "reference_databases" / "novelty_report.json",
        wrapper_key="candidates")
    dft_map = _load_json_map(data_dir / "dft_results" / "dft_results.json")

    # 3. Build candidate table
    table: list[Candidate] = []
    for i, s in enumerate(screening):
        formula = s["formula"]
        proto = s.get("prototype", "unknown")
        cid = f"{proto}_{formula}_{i:03d}"

        # Find CIF path
        cif_glob = list((data_dir / "candidates" / "raw").glob(f"*_{formula}.cif"))
        cif_path = str(cif_glob[0].relative_to(PROJECT_ROOT)) if cif_glob else ""

        c = Candidate(
            id=cid, formula=formula, prototype=proto,
            species_map=s.get("species_map", {}), cif_path=cif_path,
        )

        # M3GNet results
        if s.get("e_per_atom") is not None:
            c.m3gnet_energy_per_atom = s["e_per_atom"]
            c.stage_m3gnet = "completed"
            # Check for relaxed CIF
            relaxed = data_dir / "candidates" / "relaxed" / f"{formula}_relaxed.cif"
            shortlisted = list((ml_dir / "shortlisted").glob(f"*_{formula}.cif"))
            if relaxed.exists():
                c.relaxed_cif_path = str(relaxed.relative_to(PROJECT_ROOT))
            elif shortlisted:
                c.relaxed_cif_path = str(shortlisted[0].relative_to(PROJECT_ROOT))

        # MEGNet results
        if s.get("eform_per_atom") is not None:
            c.megnet_eform = s["eform_per_atom"]
            c.stage_megnet = "completed"
        if s.get("bandgap_ev") is not None:
            c.megnet_bandgap = s["bandgap_ev"]
            if c.stage_megnet != "completed":
                c.stage_megnet = "completed"

        # Single-model BETE-NET (from screening_all)
        if s.get("predicted_tc") is not None:
            c.tc_mean = s["predicted_tc"]
            c.lambda_mean = s.get("predicted_lambda")
            c.omega_log_mean = s.get("predicted_omega_log")
            c.stage_betenet = "completed"

        # Override with ensemble stats if available
        ens = ensemble_map.get(formula)
        if ens:
            c.tc_mean = ens["tc_mean"]
            c.tc_std = ens.get("tc_std")
            c.lambda_mean = ens.get("lambda_mean")
            c.lambda_std = ens.get("lambda_std")
            c.omega_log_mean = ens.get("omega_log_mean")
            c.tc_rel_uncertainty = ens.get("tc_rel_uncertainty")
            c.stage_betenet = "completed"

        # Convex hull stability
        hull = hull_map.get(formula)
        if hull:
            c.e_above_hull_ev = hull.get("e_above_hull")
            c.is_stable_mp = (c.e_above_hull_ev is not None and c.e_above_hull_ev < 0.05)
            c.stage_stability = "completed"

        # Novelty
        nov = novelty_map.get(formula)
        if nov:
            c.is_novel = nov.get("is_novel")
            c.max_known_tc_k = nov.get("max_known_tc_K")
            c.db_matches = [
                f"{m['database']}:{m.get('entry_id', '')} Tc={m.get('tc_K')}K"
                for m in nov.get("matches", [])[:10]
            ]
            c.stage_novelty = "completed"

        # DFT results
        dft_entry = dft_map.get(formula)
        if dft_entry and dft_entry.get("status") == "completed":
            c.dft_dir = f"data/dft_results/{formula}"
            c.dft_is_metallic = dft_entry.get("is_metallic")
            c.dft_band_gap_ev = dft_entry.get("band_gap_eV", dft_entry.get("band_gap"))
            c.dft_fermi_energy_ev = dft_entry.get("fermi_energy_eV", dft_entry.get("fermi_energy"))
            c.dft_relaxed_energy_ry = dft_entry.get("relaxed_energy_Ry")
            c.dft_has_imaginary = dft_entry.get("has_imaginary_modes")
            freqs = dft_entry.get("phonon_frequencies_cm1")
            if freqs:
                c.dft_phonon_freqs_cm1 = freqs
            c.stage_dft_relax = "completed"
            c.stage_dft_scf = "completed"
            if dft_entry.get("bands_converged"):
                c.stage_dft_bands = "completed"
            if dft_entry.get("phonon_converged"):
                c.stage_dft_phonon = "completed"

        # Infer skipped stages from screening results
        passed = s.get("passed_all", False)
        if c.stage_m3gnet == "pending" and s.get("e_per_atom") is None:
            c.stage_m3gnet = "failed"
            for st in ("stage_megnet", "stage_betenet", "stage_plausibility"):
                setattr(c, st, "skipped")
        elif not passed and c.stage_betenet == "pending":
            if c.megnet_eform is not None and c.megnet_eform > 0.1:
                c.stage_betenet = "skipped"
                c.stage_plausibility = "skipped"
            elif c.megnet_bandgap is not None and c.megnet_bandgap > 0.5:
                c.stage_betenet = "skipped"
                c.stage_plausibility = "skipped"

        # Mark plausibility completed for all that have betenet done
        if c.stage_betenet == "completed" and c.stage_plausibility == "pending":
            c.stage_plausibility = "completed"

        table.append(c)

    save_table(table)
    log.info("Bootstrapped %d candidates from existing data", len(table))

    # Verify key entries
    for check_formula in ("MgB2", "LaN2"):
        c = _find_candidate(table, check_formula)
        if c:
            log.info("  %s: stages m3gnet=%s megnet=%s betenet=%s dft_relax=%s",
                     check_formula, c.stage_m3gnet, c.stage_megnet,
                     c.stage_betenet, c.stage_dft_relax)

    return table
