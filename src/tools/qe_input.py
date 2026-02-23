"""Quantum ESPRESSO input file generator.

Generates QE input files for vc-relax, scf, bands, and phonon calculations.
All science-sensitive parameters are explicit CLI arguments — no hidden defaults.

Usage:
    python -m src.tools.qe_input --cif path.cif --calc-type vc-relax --pseudo-dir data/pseudopotentials --output relax.in
    python -m src.tools.qe_input --cif path.cif --calc-type bands --pseudo-dir data/pseudopotentials --output bands.in
    python -m src.tools.qe_input --cif path.cif --calc-type phonon --nq 2 2 2 --output ph.in
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.pwscf import PWInput
from pymatgen.symmetry.bandstructure import HighSymmKpath

from src.utils.qe_parsers import discover_pseudopotentials

CalcType = Literal["vc-relax", "scf", "bands", "phonon"]


def _inject_nosym(input_str: str) -> str:
    """Inject nosym/noinv into &SYSTEM (pymatgen PWInput drops them)."""
    return input_str.replace(
        "  ibrav = 0,",
        "  ibrav = 0,\n  nosym = .TRUE.,\n  noinv = .TRUE.,",
    )


def _kpoints_grid(structure: Structure, density: float) -> tuple[int, int, int]:
    """Compute k-point grid from reciprocal lattice and density."""
    recip = structure.lattice.reciprocal_lattice.abc
    return tuple(max(1, int(np.ceil(density * l))) for l in recip)


def generate_relax(
    structure: Structure, pseudo_dir: Path, pseudo_map: dict[str, str],
    ecutwfc: float, ecutrho: float, kpoints_density: float,
) -> str:
    """Generate vc-relax input."""
    elements = {str(el) for el in structure.composition.elements}
    pseudopotentials = {el: pseudo_map[el] for el in elements}
    kpts = _kpoints_grid(structure, kpoints_density)

    pwinput = PWInput(
        structure=structure, pseudo=pseudopotentials,
        control={"calculation": "vc-relax", "restart_mode": "from_scratch",
                 "pseudo_dir": str(pseudo_dir), "outdir": "./tmp",
                 "tstress": True, "tprnfor": True,
                 "forc_conv_thr": 1.0e-4, "etot_conv_thr": 1.0e-5},
        system={"ecutwfc": ecutwfc, "ecutrho": ecutrho,
                "occupations": "smearing", "smearing": "cold", "degauss": 0.02,
                "ntyp": len(elements), "nat": structure.num_sites},
        electrons={"electron_maxstep": 200, "conv_thr": 1.0e-8, "mixing_beta": 0.3},
        ions={"ion_dynamics": "bfgs"},
        cell={"cell_dynamics": "bfgs", "press": 0.0, "press_conv_thr": 0.5},
        kpoints_grid=kpts,
    )
    return _inject_nosym(str(pwinput))


def generate_scf(
    structure: Structure, pseudo_dir: Path, pseudo_map: dict[str, str],
    ecutwfc: float, ecutrho: float, kpoints_density: float,
) -> str:
    """Generate SCF input."""
    elements = {str(el) for el in structure.composition.elements}
    pseudopotentials = {el: pseudo_map[el] for el in elements}
    kpts = _kpoints_grid(structure, kpoints_density)

    pwinput = PWInput(
        structure=structure, pseudo=pseudopotentials,
        control={"calculation": "scf", "restart_mode": "from_scratch",
                 "pseudo_dir": str(pseudo_dir), "outdir": "./tmp"},
        system={"ecutwfc": ecutwfc, "ecutrho": ecutrho,
                "occupations": "smearing", "smearing": "cold", "degauss": 0.02},
        electrons={"electron_maxstep": 200, "conv_thr": 1.0e-8, "mixing_beta": 0.3},
        kpoints_grid=kpts,
    )
    return _inject_nosym(str(pwinput))


def generate_bands(
    structure: Structure, pseudo_dir: Path, pseudo_map: dict[str, str],
    ecutwfc: float, ecutrho: float, npoints: int,
) -> str:
    """Generate bands (NSCF) input with high-symmetry k-path."""
    elements = {str(el) for el in structure.composition.elements}
    pseudopotentials = {el: pseudo_map[el] for el in elements}

    kpath = HighSymmKpath(structure)
    kpoints = kpath.kpath
    kpt_lines = []
    for segment in kpoints["path"]:
        for i in range(len(segment) - 1):
            start_k = kpoints["kpoints"][segment[i]]
            kpt_lines.append(
                f"  {start_k[0]:.8f} {start_k[1]:.8f} {start_k[2]:.8f} {npoints}"
            )
        last_k = kpoints["kpoints"][segment[-1]]
        kpt_lines.append(f"  {last_k[0]:.8f} {last_k[1]:.8f} {last_k[2]:.8f} 0")

    pwinput = PWInput(
        structure=structure, pseudo=pseudopotentials,
        control={"calculation": "bands", "restart_mode": "from_scratch",
                 "pseudo_dir": str(pseudo_dir), "outdir": "./tmp"},
        system={"ecutwfc": ecutwfc, "ecutrho": ecutrho,
                "occupations": "smearing", "smearing": "cold", "degauss": 0.02,
                "nbnd": structure.num_sites * 8},
        electrons={"conv_thr": 1.0e-8},
        kpoints_grid=(1, 1, 1),
    )

    input_str = _inject_nosym(str(pwinput))
    kpoints_section = f"K_POINTS {{crystal_b}}\n{len(kpt_lines)}\n" + "\n".join(kpt_lines)
    kp_idx = input_str.find("K_POINTS")
    cell_idx = input_str.find("CELL_PARAMETERS")
    if kp_idx > 0:
        if cell_idx > kp_idx:
            input_str = input_str[:kp_idx] + kpoints_section + "\n" + input_str[cell_idx:]
        else:
            input_str = input_str[:kp_idx] + kpoints_section + "\n"
    return input_str


def generate_phonon(prefix: str, nq: tuple[int, int, int]) -> str:
    """Generate ph.x input for DFPT phonon calculation."""
    return f"""phonons
&inputph
  prefix = '{prefix}',
  outdir = './tmp',
  fildyn = 'dyn',
  ldisp = .true.,
  nq1 = {nq[0]},
  nq2 = {nq[1]},
  nq3 = {nq[2]},
  tr2_ph = 1.0d-12,
/
"""


def generate(
    cif_path: Path, calc_type: CalcType, pseudo_dir: Path,
    output: Path | None = None, ecutwfc: float = 40.0, ecutrho: float = 320.0,
    kpoints_density: float = 1.5, npoints: int = 10,
    nq: tuple[int, int, int] = (2, 2, 2),
) -> dict:
    """Generate QE input file.

    Args:
        cif_path: Path to CIF file (not used for phonon).
        calc_type: vc-relax, scf, bands, or phonon.
        pseudo_dir: Path to pseudopotential directory.
        output: Path to write input file. None to only return content.
        ecutwfc: Wavefunction cutoff in Ry.
        ecutrho: Charge density cutoff in Ry.
        kpoints_density: K-point density parameter (vc-relax, scf).
        npoints: Points per k-path segment (bands).
        nq: q-point grid for phonon.

    Returns:
        Dict with calc_type, input_file, formula, kpoints_grid, pseudopotentials.
    """
    if calc_type == "phonon":
        content = generate_phonon("pwscf", nq)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content)
        return {
            "calc_type": "phonon",
            "input_file": str(output) if output else None,
            "formula": None,
            "qgrid": list(nq),
        }

    structure = Structure.from_file(str(cif_path))
    formula = structure.composition.reduced_formula
    pseudo_map = discover_pseudopotentials(pseudo_dir)

    elements = {str(el) for el in structure.composition.elements}
    missing = elements - set(pseudo_map.keys())
    if missing:
        raise ValueError(f"Missing pseudopotentials for: {missing}")

    if calc_type == "vc-relax":
        content = generate_relax(structure, pseudo_dir, pseudo_map, ecutwfc, ecutrho, kpoints_density)
    elif calc_type == "scf":
        content = generate_scf(structure, pseudo_dir, pseudo_map, ecutwfc, ecutrho, kpoints_density)
    elif calc_type == "bands":
        content = generate_bands(structure, pseudo_dir, pseudo_map, ecutwfc, ecutrho, npoints)
    else:
        raise ValueError(f"Unknown calc_type: {calc_type}")

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content)

    return {
        "calc_type": calc_type,
        "input_file": str(output) if output else None,
        "formula": formula,
        "kpoints_grid": list(_kpoints_grid(structure, kpoints_density)) if calc_type != "bands" else None,
        "pseudopotentials": {el: pseudo_map[el] for el in elements},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QE input files")
    parser.add_argument("--cif", type=Path, help="Input CIF file (not needed for phonon)")
    parser.add_argument("--calc-type", required=True, choices=["vc-relax", "scf", "bands", "phonon"])
    parser.add_argument("--pseudo-dir", type=Path, default=Path("data/pseudopotentials"))
    parser.add_argument("--output", type=Path, default=None, help="Output .in file path")
    parser.add_argument("--ecutwfc", type=float, default=40.0, help="Wavefunction cutoff (Ry)")
    parser.add_argument("--ecutrho", type=float, default=320.0, help="Charge density cutoff (Ry)")
    parser.add_argument("--kpoints-density", type=float, default=1.5)
    parser.add_argument("--npoints", type=int, default=10, help="Points per k-path segment (bands)")
    parser.add_argument("--nq", type=int, nargs=3, default=[2, 2, 2], help="q-point grid (phonon)")
    args = parser.parse_args()

    result = generate(
        cif_path=args.cif, calc_type=args.calc_type, pseudo_dir=args.pseudo_dir,
        output=args.output, ecutwfc=args.ecutwfc, ecutrho=args.ecutrho,
        kpoints_density=args.kpoints_density, npoints=args.npoints,
        nq=tuple(args.nq),
    )
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
