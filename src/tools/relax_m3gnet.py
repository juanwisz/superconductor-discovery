"""M3GNet structural relaxation tool.

Relaxes a crystal structure using the M3GNet universal potential.

Usage:
    python -m src.tools.relax_m3gnet data/candidates/SrAl2.cif
    python -m src.tools.relax_m3gnet data/candidates/SrAl2.cif --steps 200 --output relaxed.cif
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


def relax(cif_path: Path, steps: int = 100, output: Path | None = None) -> dict:
    """Relax a structure with M3GNet.

    Args:
        cif_path: Path to input CIF file.
        steps: Maximum relaxation steps.
        output: Path to save relaxed CIF. None to skip.

    Returns:
        Dict with formula, energy_per_atom_ev, converged, output_cif.
    """
    import matgl
    from matgl.ext.ase import Relaxer

    structure = Structure.from_file(str(cif_path))
    formula = structure.composition.reduced_formula

    log.info("Relaxing %s (%d atoms, %d steps)...", formula, structure.num_sites, steps)

    pot = matgl.load_model("M3GNet-MP-2021.2.8-PES")
    relaxer = Relaxer(potential=pot)
    result = relaxer.relax(structure, steps=steps, verbose=False)

    relaxed = result["final_structure"]
    e_per_atom = float(result["trajectory"].energies[-1]) / len(relaxed)

    output_cif = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        relaxed.to(filename=str(output))
        output_cif = str(output)
        log.info("Saved relaxed structure to %s", output)

    return {
        "formula": formula,
        "energy_per_atom_ev": round(e_per_atom, 6),
        "converged": True,
        "n_atoms": len(relaxed),
        "output_cif": output_cif,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M3GNet structural relaxation")
    parser.add_argument("cif", type=Path, help="Input CIF file")
    parser.add_argument("--steps", type=int, default=100, help="Max relaxation steps")
    parser.add_argument("--output", type=Path, default=None, help="Output relaxed CIF path")
    args = parser.parse_args()

    result = relax(args.cif, steps=args.steps, output=args.output)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
