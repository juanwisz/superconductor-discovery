"""Shared BEE-NET CSO loading and Eliashberg spectral function analysis.

Provides a single, correct implementation of BEE-NET module loading
(sys.path swapping) and alpha2F → Tc conversion (Allen-Dynes formula).

Previously duplicated in run_pipeline.py, orchestrator.py, and
scripts/rerun_betenet_ensemble.py.
"""
from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BETE_NET_DIR = PROJECT_ROOT / "external" / "BETE-NET"

# BETE-NET frequency grid: 51 bins from 0.25 to 100.25 meV, step 2
FREQ_BINS_MEV = np.arange(0.25, 101, 2)
DELTA_OMEGA = 2.0  # meV
KB_MEV_PER_K = 0.08617  # meV/K
MU_STAR = 0.09  # Coulomb pseudopotential (paper's Pred_CSO notebook)

# Cached BETE-NET modules (loaded once via sys.path swap)
_build_data_fn = None
_get_model_fn = None


def _load_betenet_modules() -> tuple:
    """Import BETE-NET data and training modules, caching them.

    Returns:
        Tuple of (build_data, get_model) callables.
    """
    global _build_data_fn, _get_model_fn
    if _build_data_fn is not None:
        return _build_data_fn, _get_model_fn

    saved_path = sys.path.copy()
    saved_modules = {k: v for k, v in sys.modules.items() if k.startswith("utils")}
    for k in list(sys.modules):
        if k.startswith("utils"):
            del sys.modules[k]

    sys.path.insert(0, str(BETE_NET_DIR))
    try:
        from utils.data import build_data
        from utils.training import get_model
        _build_data_fn = build_data
        _get_model_fn = get_model
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k.startswith("utils"):
                del sys.modules[k]
        sys.modules.update(saved_modules)

    return _build_data_fn, _get_model_fn


def alpha2f_to_tc(alpha2f: np.ndarray) -> dict[str, float]:
    """Compute lambda, omega_log, and Tc from predicted alpha2F(omega).

    Uses Allen-Dynes formula with mu*=0.09.

    Args:
        alpha2f: Array of shape (51,) — Eliashberg spectral function values.

    Returns:
        Dict with 'lambda', 'omega_log_K', 'tc_K'.
    """
    alpha2f = np.clip(alpha2f, 0.0, None)
    freqs = FREQ_BINS_MEV

    # Skip first bin (omega=0.25 meV) — huge 1/omega weight dominates.
    # Paper's cal_lamb: for i in range(1, len(freq_w)).
    freqs = freqs[1:]
    alpha2f = alpha2f[1:]

    integrand = alpha2f / freqs
    lam = 2.0 * np.sum(integrand) * DELTA_OMEGA

    if lam < 0.01:
        return {"lambda": 0.0, "omega_log_K": 0.0, "tc_K": 0.0}

    log_integrand = integrand * np.log(freqs)
    omega_log_mev = np.exp((2.0 / lam) * np.sum(log_integrand) * DELTA_OMEGA)
    omega_log_k = omega_log_mev / KB_MEV_PER_K

    # Allen-Dynes formula
    denom = lam - MU_STAR * (1.0 + 0.62 * lam)
    if denom <= 0:
        tc = 0.0
    else:
        tc = (omega_log_k / 1.2) * np.exp(-1.04 * (1.0 + lam) / denom)

    return {"lambda": lam, "omega_log_K": omega_log_k, "tc_K": max(tc, 0.0)}


def load_betenet_ensemble(
    model_dir: Optional[Path] = None,
) -> list:
    """Load all BETE-NET CSO ensemble models.

    Args:
        model_dir: Directory containing model_cso_*.pt files.
                   Defaults to external/BETE-NET/CSO/.

    Returns:
        List of loaded, eval-mode PyTorch models.

    Raises:
        FileNotFoundError: If no model files found.
    """
    _, get_model = _load_betenet_modules()

    cso_dir = model_dir or (BETE_NET_DIR / "CSO")
    model_files = sorted(cso_dir.glob("model_cso_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No BETE-NET CSO models found in {cso_dir}")

    # num_neighbors must match training value: mean neighbors per atom in
    # the 806-structure training database at r_max=4.0 with self_interaction.
    init_dict = dict(
        in_dim=118, em_dim=64,
        irreps_in="64x0e", irreps_out="51x0e",
        irreps_node_attr="64x0e", layers=2, mul=32, lmax=1,
        max_radius=4.0, num_neighbors=16.85,
        reduce_output=True, p=0.0,
    )

    models = []
    for mf in model_files:
        model, _, _ = get_model(init_dict, device="cpu")
        state = torch.load(mf, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        models.append(model)

    log.info("Loaded %d BETE-NET ensemble models from %s", len(models), cso_dir)
    return models


def predict_single(
    structure: "Structure",
    models: list,
) -> Optional[dict[str, float]]:
    """Run BEE-NET CSO ensemble on a single structure.

    Args:
        structure: pymatgen Structure.
        models: List of loaded ensemble models.

    Returns:
        Dict with tc_mean, tc_std, lambda_mean, lambda_std, omega_log_mean,
        omega_log_std, n_models. None if prediction fails.
    """
    from pymatgen.io.ase import AseAtomsAdaptor

    build_data, _ = _load_betenet_modules()
    atoms = AseAtomsAdaptor.get_atoms(structure)

    class _Entry:
        def __init__(self, a: object) -> None:
            self.structure = a
            self.target = np.zeros(len(FREQ_BINS_MEV))

    try:
        data = build_data(_Entry(atoms), r_max=4.0, embed_ph_dos=False, embed_e_dos=False)
        if data.batch is None:
            data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
    except Exception as e:
        log.debug("build_data failed: %s", e)
        return None

    tc_values, lam_values, wlog_values = [], [], []
    with torch.no_grad():
        for model in models:
            try:
                data_copy = copy.deepcopy(data)
                out = model(data_copy).squeeze().numpy()
                result = alpha2f_to_tc(out)
                tc_values.append(result["tc_K"])
                lam_values.append(result["lambda"])
                wlog_values.append(result["omega_log_K"])
            except Exception:
                pass

    if len(tc_values) < 10:
        return None

    tc_arr = np.array(tc_values)
    lam_arr = np.array(lam_values)
    wlog_arr = np.array(wlog_values)

    return {
        "tc_mean": float(np.mean(tc_arr)),
        "tc_std": float(np.std(tc_arr)),
        "lambda_mean": float(np.mean(lam_arr)),
        "lambda_std": float(np.std(lam_arr)),
        "omega_log_mean": float(np.mean(wlog_arr)),
        "omega_log_std": float(np.std(wlog_arr)),
        "n_models": len(tc_values),
    }
