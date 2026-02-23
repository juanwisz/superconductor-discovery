"""MEGNet formation energy prediction tool.

Predicts formation energy per atom using MEGNet-MP-2018.6.1-Eform.

Usage:
    python -m src.tools.predict_eform data/candidates/SrAl2_relaxed.cif
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

os.environ["MATGL_BACKEND"] = "DGL"

from pathlib import Path

from pymatgen.core import Structure

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
log = logging.getLogger(__name__)


def predict(cif_path: Path) -> dict:
    """Predict formation energy for a structure.

    Args:
        cif_path: Path to CIF file.

    Returns:
        Dict with formula, eform_per_atom_ev, model.
    """
    import matgl

    structure = Structure.from_file(str(cif_path))
    formula = structure.composition.reduced_formula

    log.info("Predicting Eform for %s...", formula)

    model = matgl.load_model("MEGNet-MP-2018.6.1-Eform")
    eform = float(model.predict_structure(structure))

    return {
        "formula": formula,
        "eform_per_atom_ev": round(eform, 6),
        "model": "MEGNet-MP-2018.6.1-Eform",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MEGNet formation energy prediction")
    parser.add_argument("cif", type=Path, help="Input CIF file")
    args = parser.parse_args()

    result = predict(args.cif)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
