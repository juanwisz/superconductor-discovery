"""End-to-end superconductor screening pipeline.

Generates candidates from crystal prototypes via elemental substitution,
then screens with M3GNet (relaxation), MEGNet (formation energy), and
BETE-NET CSO ensemble (Tc prediction via Eliashberg spectral function).

Usage:
    cd superconductor && source .venv/bin/activate
    python src/run_pipeline.py [--max-candidates 5000]
"""
from __future__ import annotations

import os

os.environ["MATGL_BACKEND"] = "DGL"

import copy
import itertools
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BETE_NET_DIR = PROJECT_ROOT / "external" / "BETE-NET"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils.prototypes import ALL_PROTOTYPES

# BETE-NET has its own utils/ package — we import its modules by temporarily
# swapping sys.path so that 'from utils.model import ...' resolves to BETE-NET's.
_betenet_data_mod = None
_betenet_training_mod = None


def _load_betenet_modules():
    """Import BETE-NET data and training modules, caching them."""
    global _betenet_data_mod, _betenet_training_mod
    if _betenet_data_mod is not None:
        return

    saved_path = sys.path.copy()
    saved_modules = {k: v for k, v in sys.modules.items() if k.startswith("utils")}
    # Remove our utils from cache so BETE-NET's utils is found
    for k in list(sys.modules):
        if k.startswith("utils"):
            del sys.modules[k]

    sys.path.insert(0, str(BETE_NET_DIR))
    try:
        from utils.data import build_data  # noqa: F811
        from utils.training import get_model  # noqa: F811
        _betenet_data_mod = type("M", (), {"build_data": staticmethod(build_data)})
        _betenet_training_mod = type("M", (), {"get_model": staticmethod(get_model)})
    finally:
        # Restore original path and modules
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k.startswith("utils"):
                del sys.modules[k]
        sys.modules.update(saved_modules)

warnings.filterwarnings("ignore", message=".*torch_scatter.*")
warnings.filterwarnings("ignore", message=".*torch_sparse.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            str(PROJECT_ROOT / "logs" / "run_pipeline.log"), mode="w"
        ),
    ],
)
log = logging.getLogger(__name__)

# --- Element sets for each prototype site ---
A15_A = ["Nb", "V", "Ta", "Ti", "Zr", "Hf", "Mo", "W", "Cr"]
A15_B = ["Sn", "Ge", "Si", "Ga", "Al", "In", "Sb", "Pb"]

MGB2_A = ["Mg", "Ca", "Sr", "Ba", "Sc", "Y", "La", "Ti", "Zr", "Hf",
          "V", "Nb", "Ta", "Li", "Na", "Be", "Al"]
MGB2_B = ["B", "C", "N", "Si", "Ge", "Al", "Ga", "P"]

NACL_A = ["Ti", "V", "Nb", "Ta", "Zr", "Hf", "Mo", "W", "Cr"]
NACL_B = ["N", "C", "B", "Si"]

THC_A = ["Ba", "Sr", "Ca", "La", "Y", "Eu", "K"]
THC_B = ["Fe", "Co", "Ni", "Ru", "Rh", "Ir", "Pd", "Pt", "Mn", "Cr"]
THC_C = ["As", "P", "Se", "S", "Si", "Ge", "Sb"]

BCC_A = ["Nb", "V", "Ta", "Ti", "Zr", "Hf", "Mo", "W", "Cr", "Re"]

LAVES_A = ["Zr", "Hf", "Ti", "Y", "La", "Sc", "Ca", "Sr", "Ba"]
LAVES_B = ["V", "Cr", "Mn", "Fe", "Co", "Ni", "Ru", "Rh", "Ir"]

HEUSLER_A = ["Ni", "Co", "Fe", "Pd", "Pt", "Cu", "Mn"]
HEUSLER_B = ["Ti", "V", "Nb", "Zr", "Hf", "Sc", "Y", "Mn"]
HEUSLER_C = ["Sn", "Sb", "Ga", "Al", "In", "Si", "Ge"]

SITE_ELEMENTS: dict[str, dict[str, list[str]]] = {
    "A15": {"A": A15_A, "B": A15_B},
    "MgB2": {"A": MGB2_A, "B": MGB2_B},
    "NaCl": {"A": NACL_A, "B": NACL_B},
    "ThCr2Si2": {"A": THC_A, "B": THC_B, "C": THC_C},
    "BCC": {"A": BCC_A},
    "Laves_C15": {"A": LAVES_A, "B": LAVES_B},
    "Heusler_L21": {"A": HEUSLER_A, "B": HEUSLER_B, "C": HEUSLER_C},
}


def generate_all_candidates(
    max_per_prototype: int = 2000,
) -> list[dict]:
    """Generate candidate structures from all prototypes.

    Returns list of dicts with 'structure', 'formula', 'prototype', 'species_map'.
    """
    candidates: list[dict] = []
    seen_formulas: set[str] = set()

    for proto in ALL_PROTOTYPES:
        site_els = SITE_ELEMENTS[proto.name]
        site_keys = sorted(site_els.keys())
        element_lists = [site_els[k] for k in site_keys]

        count = 0
        for combo in itertools.product(*element_lists):
            if count >= max_per_prototype:
                break

            species_map = dict(zip(site_keys, combo))

            if len(set(combo)) < len(combo):
                continue

            try:
                struct = proto.build_structure(species_map)
                formula = struct.composition.reduced_formula

                if formula in seen_formulas:
                    continue
                seen_formulas.add(formula)

                candidates.append({
                    "structure": struct,
                    "formula": formula,
                    "prototype": proto.name,
                    "species_map": species_map,
                    "n_atoms": struct.num_sites,
                })
                count += 1

            except Exception as e:
                log.debug("Failed %s %s: %s", proto.name, species_map, e)

        log.info("Prototype %s: generated %d candidates", proto.name, count)

    log.info("Total unique candidates: %d", len(candidates))
    return candidates


# ---------------------------------------------------------------------------
# Filter 1: M3GNet structural relaxation
# ---------------------------------------------------------------------------

def relax_m3gnet(candidates: list[dict]) -> list[dict]:
    """Relax all candidates with M3GNet. Keeps all that converge."""
    log.info("Filter 1: M3GNet relaxation (%d candidates)...", len(candidates))
    import matgl
    from matgl.ext.ase import Relaxer

    pot = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    relaxer = Relaxer(potential=pot)
    passed: list[dict] = []

    for i, cand in enumerate(candidates):
        if i % 50 == 0:
            log.info("  M3GNet: %d/%d processed, %d relaxed", i, len(candidates), len(passed))
        try:
            result = relaxer.relax(cand["structure"], steps=100, verbose=False)
            relaxed = result["final_structure"]
            e_per_atom = float(result["trajectory"].energies[-1]) / len(relaxed)

            cand["relaxed_structure"] = relaxed
            cand["e_per_atom"] = e_per_atom
            passed.append(cand)

        except Exception as e:
            log.debug("M3GNet failed for %s: %s", cand["formula"], e)

    log.info("Filter 1 result: %d/%d relaxed successfully", len(passed), len(candidates))
    return passed


# ---------------------------------------------------------------------------
# Filter 2: MEGNet formation energy
# ---------------------------------------------------------------------------

def screen_megnet_eform(
    candidates: list[dict], threshold: float = 0.1,
) -> list[dict]:
    """Keep candidates with MEGNet-predicted formation energy < threshold eV/atom."""
    log.info("Filter 2: MEGNet Eform (%d candidates, threshold %.2f eV/atom)...",
             len(candidates), threshold)
    import matgl

    model = matgl.load_model("MEGNet-MP-2018.6.1-Eform")
    passed: list[dict] = []

    for i, cand in enumerate(candidates):
        struct = cand.get("relaxed_structure", cand["structure"])
        try:
            eform = float(model.predict_structure(struct))
            cand["eform_per_atom"] = eform
            if eform < threshold:
                passed.append(cand)
        except Exception as e:
            log.debug("MEGNet Eform failed for %s: %s", cand["formula"], e)

    log.info("Filter 2 result: %d/%d passed (Eform < %.2f eV/atom)",
             len(passed), len(candidates), threshold)
    return passed


# ---------------------------------------------------------------------------
# Filter 3: MEGNet band gap (keep metals/semimetals)
# ---------------------------------------------------------------------------

def screen_megnet_bandgap(
    candidates: list[dict], max_gap: float = 0.5,
) -> list[dict]:
    """Keep candidates with MEGNet-predicted band gap < max_gap eV (metals).

    The MFI model requires an integer state_attr (fidelity index). We use 0 (PBE).
    """
    log.info("Filter 3: MEGNet BandGap (%d candidates, max %.2f eV)...",
             len(candidates), max_gap)
    import matgl
    from matgl.ext._pymatgen_dgl import Structure2Graph
    from matgl.graph._compute_dgl import compute_pair_vector_and_distance

    wrapper = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
    model = wrapper.model
    graph_converter = Structure2Graph(
        element_types=model.element_types, cutoff=model.cutoff,
    )
    passed: list[dict] = []

    for i, cand in enumerate(candidates):
        struct = cand.get("relaxed_structure", cand["structure"])
        try:
            g, lat, _ = graph_converter.get_graph(struct)
            g.edata["pbc_offshift"] = torch.matmul(g.edata["pbc_offset"], lat[0])
            g.ndata["pos"] = g.ndata["frac_coords"] @ lat[0]
            _, bond_dist = compute_pair_vector_and_distance(g)
            g.edata["edge_attr"] = model.bond_expansion(bond_dist)
            state_attr = torch.tensor([0]).long()  # PBE fidelity index
            result = model(g=g, state_attr=state_attr).detach()
            gap = float(wrapper.transformer.inverse_transform(result))
            cand["bandgap_ev"] = gap
            if gap < max_gap:
                passed.append(cand)
        except Exception as e:
            log.debug("MEGNet BandGap failed for %s: %s", cand["formula"], e)

    log.info("Filter 3 result: %d/%d passed (gap < %.2f eV)",
             len(passed), len(candidates), max_gap)
    return passed


# ---------------------------------------------------------------------------
# Filter 4: BETE-NET CSO ensemble Tc prediction
# ---------------------------------------------------------------------------

# BETE-NET frequency grid: 51 bins from 0.25 to 100.25 meV, step 2
FREQ_BINS_MEV = np.arange(0.25, 101, 2)
DELTA_OMEGA = 2.0  # meV
KB_MEV_PER_K = 0.08617  # meV/K
MU_STAR = 0.1  # Coulomb pseudopotential


def _alpha2f_to_tc(alpha2f: np.ndarray) -> dict[str, float]:
    """Compute lambda, omega_log, Tc from predicted alpha2F(omega).

    Args:
        alpha2f: Array of shape (51,) -- Eliashberg spectral function values.

    Returns:
        Dict with 'lambda', 'omega_log_K', 'tc_K'.
    """
    alpha2f = np.clip(alpha2f, 0.0, None)
    freqs = FREQ_BINS_MEV

    # Avoid division by zero at first bin
    safe_freqs = np.where(freqs > 0.01, freqs, 0.01)

    integrand = alpha2f / safe_freqs
    lam = 2.0 * np.sum(integrand) * DELTA_OMEGA

    if lam < 0.01:
        return {"lambda": 0.0, "omega_log_K": 0.0, "tc_K": 0.0}

    log_integrand = integrand * np.log(safe_freqs)
    omega_log_mev = np.exp((2.0 / lam) * np.sum(log_integrand) * DELTA_OMEGA)
    omega_log_k = omega_log_mev / KB_MEV_PER_K

    # Allen-Dynes formula
    denom = lam - MU_STAR * (1.0 + 0.62 * lam)
    if denom <= 0:
        tc = 0.0
    else:
        tc = (omega_log_k / 1.2) * np.exp(
            -1.04 * (1.0 + lam) / denom
        )

    return {"lambda": lam, "omega_log_K": omega_log_k, "tc_K": max(tc, 0.0)}


def _load_betenet_ensemble() -> list:
    """Load BETE-NET CSO ensemble models."""
    _load_betenet_modules()
    betenet_get_model = _betenet_training_mod.get_model

    cso_dir = BETE_NET_DIR / "CSO"
    model_files = sorted(cso_dir.glob("model_cso_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No BETE-NET CSO models found in {cso_dir}")

    init_dict = dict(
        in_dim=118, em_dim=64,
        irreps_in="64x0e", irreps_out="51x0e",
        irreps_node_attr="64x0e", layers=2, mul=32, lmax=1,
        max_radius=4.0, num_neighbors=1.0,
        reduce_output=True, p=0.0,
    )

    models = []
    for mf in model_files:
        model, _, _ = betenet_get_model(init_dict, device="cpu")
        state = torch.load(mf, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        models.append(model)
        log.info("  Loaded BETE-NET model: %s", mf.name)

    return models


def _predict_tc_single(
    structure: Structure, models: list,
) -> dict[str, float] | None:
    """Run BETE-NET CSO ensemble on a single structure. Returns Tc dict or None."""
    _load_betenet_modules()
    build_data = _betenet_data_mod.build_data

    atoms = AseAtomsAdaptor.get_atoms(structure)

    class _Entry:
        def __init__(self, atoms_obj: object) -> None:
            self.structure = atoms_obj
            self.target = np.zeros(len(FREQ_BINS_MEV))

    entry = _Entry(atoms)

    try:
        data = build_data(entry, r_max=4.0, embed_ph_dos=False, embed_e_dos=False)
        # Single structure needs batch index for scatter_mean readout
        if data.batch is None:
            data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
    except Exception as e:
        log.debug("build_data failed: %s", e)
        return None

    predictions = []
    with torch.no_grad():
        for model in models:
            try:
                # Model mutates data.x in-place — must deepcopy each time
                data_copy = copy.deepcopy(data)
                out = model(data_copy)
                predictions.append(out.squeeze().numpy())
            except Exception as e:
                log.debug("BETE-NET forward failed: %s", e)

    if not predictions:
        return None

    mean_a2f = np.mean(predictions, axis=0)
    return _alpha2f_to_tc(mean_a2f)


def screen_betenet_tc(
    candidates: list[dict], tc_threshold: float = 5.0,
) -> list[dict]:
    """Filter 4: BETE-NET CSO Tc prediction. Keep candidates with Tc > threshold."""
    log.info("Filter 4: BETE-NET Tc (%d candidates, threshold %.1f K)...",
             len(candidates), tc_threshold)

    models = _load_betenet_ensemble()
    log.info("  Loaded %d ensemble models", len(models))

    passed: list[dict] = []
    for i, cand in enumerate(candidates):
        if i % 20 == 0:
            log.info("  BETE-NET: %d/%d processed, %d passed", i, len(candidates), len(passed))

        struct = cand.get("relaxed_structure", cand["structure"])
        result = _predict_tc_single(struct, models)

        if result is None:
            continue

        cand["predicted_tc"] = result["tc_K"]
        cand["predicted_lambda"] = result["lambda"]
        cand["predicted_omega_log"] = result["omega_log_K"]

        if result["tc_K"] > tc_threshold:
            passed.append(cand)

    log.info("Filter 4 result: %d/%d passed (Tc > %.1f K)",
             len(passed), len(candidates), tc_threshold)
    return passed


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(
    all_candidates: list[dict],
    passed_candidates: list[dict],
    output_dir: Path,
) -> None:
    """Save pipeline results to JSON and CIF files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for c in all_candidates:
        summary.append({
            "formula": c["formula"],
            "prototype": c["prototype"],
            "species_map": c.get("species_map"),
            "n_atoms": c["n_atoms"],
            "e_per_atom": c.get("e_per_atom"),
            "eform_per_atom": c.get("eform_per_atom"),
            "bandgap_ev": c.get("bandgap_ev"),
            "predicted_tc": c.get("predicted_tc"),
            "predicted_lambda": c.get("predicted_lambda"),
            "predicted_omega_log": c.get("predicted_omega_log"),
            "passed_all": c in passed_candidates,
        })
    with open(output_dir / "screening_all.json", "w") as f:
        json.dump(summary, f, indent=2)

    shortlist_dir = output_dir / "shortlisted"
    shortlist_dir.mkdir(exist_ok=True)
    shortlist_summary = []
    for i, c in enumerate(passed_candidates):
        struct = c.get("relaxed_structure", c["structure"])
        cif_name = f"{i:04d}_{c['formula']}.cif"
        struct.to(filename=str(shortlist_dir / cif_name))
        shortlist_summary.append({
            "index": i,
            "formula": c["formula"],
            "prototype": c["prototype"],
            "species_map": c.get("species_map"),
            "n_atoms": c["n_atoms"],
            "e_per_atom": c.get("e_per_atom"),
            "eform_per_atom": c.get("eform_per_atom"),
            "bandgap_ev": c.get("bandgap_ev"),
            "predicted_tc": c.get("predicted_tc"),
            "predicted_lambda": c.get("predicted_lambda"),
            "predicted_omega_log": c.get("predicted_omega_log"),
            "cif_file": cif_name,
        })

    with open(output_dir / "shortlisted_candidates.json", "w") as f:
        json.dump(shortlist_summary, f, indent=2)

    log.info("Saved %d shortlisted candidates to %s", len(passed_candidates), shortlist_dir)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Superconductor screening pipeline")
    parser.add_argument("--max-candidates", type=int, default=5000)
    parser.add_argument("--tc-threshold", type=float, default=5.0)
    parser.add_argument("--eform-threshold", type=float, default=0.1)
    parser.add_argument("--bandgap-max", type=float, default=0.5)
    args = parser.parse_args()

    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
    t0 = time.time()

    # Phase 1: Generate candidates
    log.info("=== Phase 1: Candidate Generation ===")
    max_per_proto = args.max_candidates // len(ALL_PROTOTYPES)
    all_candidates = generate_all_candidates(max_per_prototype=max_per_proto)

    # Phase 2a: M3GNet relaxation
    log.info("=== Phase 2a: M3GNet Relaxation ===")
    relaxed = relax_m3gnet(all_candidates)

    # Phase 2b: MEGNet formation energy
    log.info("=== Phase 2b: MEGNet Formation Energy ===")
    stable = screen_megnet_eform(relaxed, threshold=args.eform_threshold)

    # Phase 2c: MEGNet band gap (keep metals)
    log.info("=== Phase 2c: MEGNet Band Gap ===")
    metals = screen_megnet_bandgap(stable, max_gap=args.bandgap_max)

    # Phase 2d: BETE-NET Tc prediction
    log.info("=== Phase 2d: BETE-NET Tc Prediction ===")
    tc_candidates = screen_betenet_tc(metals, tc_threshold=args.tc_threshold)

    elapsed = time.time() - t0

    # Save results
    output_dir = PROJECT_ROOT / "data" / "ml_predictions"
    save_results(all_candidates, tc_candidates, output_dir)

    # Summary
    log.info("=== Pipeline Summary ===")
    log.info("Total candidates generated: %d", len(all_candidates))
    log.info("Passed M3GNet relaxation:   %d", len(relaxed))
    log.info("Passed MEGNet Eform:        %d", len(stable))
    log.info("Passed MEGNet BandGap:      %d", len(metals))
    log.info("Passed BETE-NET Tc > %.1f K: %d", args.tc_threshold, len(tc_candidates))
    log.info("Elapsed time:               %.1f minutes", elapsed / 60)
    log.info("")
    log.info("Top candidates by predicted Tc:")
    ranked = sorted(tc_candidates, key=lambda c: c.get("predicted_tc", 0), reverse=True)
    for c in ranked[:20]:
        log.info(
            "  %s (proto=%s, Tc=%.1f K, lam=%.2f, wlog=%.0f K, Ef=%.3f eV, gap=%.2f eV)",
            c["formula"], c["prototype"],
            c.get("predicted_tc", 0), c.get("predicted_lambda", 0),
            c.get("predicted_omega_log", 0), c.get("eform_per_atom", 0),
            c.get("bandgap_ev", 0),
        )


if __name__ == "__main__":
    main()
