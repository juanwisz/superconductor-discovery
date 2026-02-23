"""Parse Quantum ESPRESSO output files.

Extracts results from QE calculations: energies, convergence,
band gaps, phonon frequencies.

Usage:
    python -m src.tools.qe_parse --output relax.out --calc-type vc-relax
    python -m src.tools.qe_parse --output bands.out --calc-type bands
    python -m src.tools.qe_parse --calc-dir data/dft_results/SrAl2 --calc-type phonon
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.utils.qe_parsers import (
    parse_bands_output,
    parse_phonon_output,
    parse_relax_output,
    parse_relaxed_structure,
)


def parse(
    output: Path | None = None, calc_dir: Path | None = None,
    calc_type: str = "vc-relax",
) -> dict:
    """Parse QE output file.

    Args:
        output: Path to .out file (vc-relax, scf, bands).
        calc_dir: Directory containing ph.out (phonon).
        calc_type: vc-relax, scf, bands, or phonon.

    Returns:
        Dict with parsed results (varies by calc_type).
    """
    if calc_type == "phonon":
        if calc_dir is None:
            raise ValueError("--calc-dir required for phonon parsing")
        result = parse_phonon_output(calc_dir)
        return {
            "calc_type": "phonon",
            "converged": result["converged"],
            "has_imaginary": result["has_imaginary"],
            "min_freq_cm1": result["min_freq_cm1"],
            "n_modes": len(result["all_freqs"]),
        }

    if output is None:
        raise ValueError("--output required for non-phonon parsing")

    content = output.read_text()

    if calc_type == "vc-relax":
        parsed = parse_relax_output(content)
        parent = output.parent
        relaxed = parse_relaxed_structure(content, parent)
        relaxed_cif = None
        if relaxed is not None:
            cif_path = parent / "relaxed.cif"
            relaxed.to(filename=str(cif_path))
            relaxed_cif = str(cif_path)

        return {
            "calc_type": "vc-relax",
            "converged": parsed["converged"],
            "final_energy_ev": parsed["final_energy"],
            "final_energy_per_atom_ev": parsed["final_energy_per_atom"],
            "final_pressure_kbar": parsed["final_pressure"],
            "num_atoms": parsed["num_atoms"],
            "relaxed_cif": relaxed_cif,
        }

    if calc_type in ("scf", "bands"):
        parsed = parse_bands_output(content)
        return {
            "calc_type": calc_type,
            "fermi_energy_ev": parsed["fermi_energy"],
            "band_gap_ev": parsed["band_gap"],
            "is_metallic": parsed["is_metallic"],
        }

    raise ValueError(f"Unknown calc_type: {calc_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse QE output files")
    parser.add_argument("--output", type=Path, default=None, help="QE output file")
    parser.add_argument("--calc-dir", type=Path, default=None, help="Calc directory (phonon)")
    parser.add_argument("--calc-type", required=True,
                        choices=["vc-relax", "scf", "bands", "phonon"])
    args = parser.parse_args()

    result = parse(output=args.output, calc_dir=args.calc_dir, calc_type=args.calc_type)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
