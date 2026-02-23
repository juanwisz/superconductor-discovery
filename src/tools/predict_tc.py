"""BEE-NET CSO ensemble Tc prediction tool.

Runs 50-model ensemble and reports mean/std for Tc, lambda, omega_log.
Includes domain-smart warnings for suspicious results.

IMPORTANT: This tool is a BINARY FILTER (Tc > 1K = plausible SC).
It cannot rank candidates or predict Tc quantitatively.
See /betenet skill for full limitations.

Usage:
    python -m src.tools.predict_tc data/candidates/SrAl2_relaxed.cif
    python -m src.tools.predict_tc data/candidates/SrAl2_relaxed.cif --models-dir external/BETE-NET/CSO
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from pymatgen.core import Structure

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
log = logging.getLogger(__name__)


def predict(cif_path: Path, models_dir: Path | None = None) -> dict:
    """Predict Tc using BEE-NET CSO ensemble.

    Args:
        cif_path: Path to CIF file.
        models_dir: Directory with model_cso_*.pt files.

    Returns:
        Dict with formula, tc_mean_K, tc_std_K, lambda_mean, lambda_std,
        omega_log_mean_K, binary_pass, n_models, warnings.
    """
    from src.utils.betenet_bridge import load_betenet_ensemble, predict_single

    structure = Structure.from_file(str(cif_path))
    formula = structure.composition.reduced_formula

    log.info("Loading BEE-NET ensemble...")
    models = load_betenet_ensemble(model_dir=models_dir)

    log.info("Predicting Tc for %s (%d models)...", formula, len(models))
    result = predict_single(structure, models)

    if result is None:
        return {
            "formula": formula,
            "tc_mean_K": None,
            "binary_pass": False,
            "warnings": ["prediction_failed: build_data or <10 models succeeded"],
        }

    warnings: list[str] = []
    tc_mean = result["tc_mean"]
    tc_std = result["tc_std"]
    lam_mean = result["lambda_mean"]
    n_models = result["n_models"]

    if lam_mean > 2.0:
        warnings.append(f"lambda={lam_mean:.2f} > 2: likely stale data or unphysical")
    if tc_std > tc_mean and tc_mean > 0:
        warnings.append(f"tc_std={tc_std:.1f} > tc_mean={tc_mean:.1f}: model is guessing")
    if n_models < 40:
        warnings.append(f"n_models={n_models} < 40: biased ensemble")

    return {
        "formula": formula,
        "tc_mean_K": round(tc_mean, 2),
        "tc_std_K": round(tc_std, 2),
        "lambda_mean": round(lam_mean, 4),
        "lambda_std": round(result["lambda_std"], 4),
        "omega_log_mean_K": round(result["omega_log_mean"], 1),
        "binary_pass": tc_mean > 1.0,
        "n_models": n_models,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BEE-NET CSO ensemble Tc prediction")
    parser.add_argument("cif", type=Path, help="Input CIF file")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="Directory with model_cso_*.pt files")
    args = parser.parse_args()

    result = predict(args.cif, models_dir=args.models_dir)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
