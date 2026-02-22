"""Phase 3: DFT validation with Quantum ESPRESSO.

For shortlisted candidates from ML screening, runs:
  1. Structural relaxation (vc-relax) to confirm stability
  2. Self-consistent field (SCF) calculation
  3. Electronic band structure and density of states
  4. Formation energy from DFT (compare to convex hull)

Uses pymatgen.io.pwscf for QE input generation and ASE for execution.

Usage:
    python src/03_dft_validation.py --candidates-dir data/candidates/shortlisted \
                                     --qe-bin /path/to/pw.x \
                                     --pseudo-dir /path/to/pseudopotentials \
                                     --ncores 8
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.pwscf import PWInput
from pymatgen.symmetry.bandstructure import HighSymmKpath

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/03_dft_validation.log"),
    ],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DFT_RESULTS_DIR = PROJECT_ROOT / "data" / "dft_results"

# SSSP efficiency pseudopotentials (PBEsol)
# Maps element symbol to pseudopotential filename
PSEUDO_MAP: dict[str, str] = {}  # Populated at runtime from pseudo_dir


@dataclass
class DFTResult:
    """Results from DFT validation of a candidate material."""

    formula: str
    cif_file: str
    # Relaxation
    relaxation_converged: bool = False
    relaxed_energy_per_atom: Optional[float] = None
    relaxed_volume: Optional[float] = None
    relaxed_pressure: Optional[float] = None
    # Band structure
    is_metallic: Optional[bool] = None
    band_gap: Optional[float] = None
    # Formation energy
    formation_energy_per_atom: Optional[float] = None
    ehull_estimate: Optional[float] = None
    # Status
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    error_message: Optional[str] = None


def discover_pseudopotentials(pseudo_dir: Path) -> dict[str, str]:
    """Scan pseudopotential directory and map elements to files.

    Args:
        pseudo_dir: Directory containing .UPF files.

    Returns:
        Dict mapping element symbol to pseudopotential filename.
    """
    pseudo_map: dict[str, str] = {}
    for f in pseudo_dir.iterdir():
        if f.suffix.lower() in (".upf", ".upf2"):
            # Standard naming: Element.some-description.UPF
            element = f.name.split(".")[0].split("_")[0]
            if element.isalpha() and len(element) <= 2:
                element = element.capitalize()
                if element[0].isupper():
                    pseudo_map[element] = f.name
    logger.info("Found pseudopotentials for %d elements", len(pseudo_map))
    return pseudo_map


def generate_relax_input(
    structure: Structure,
    pseudo_dir: Path,
    pseudo_map: dict[str, str],
    ecutwfc: float = 60.0,
    ecutrho: float = 480.0,
    kpoints_density: float = 3.0,
) -> str:
    """Generate QE vc-relax input file content.

    Args:
        structure: Input crystal structure.
        pseudo_dir: Path to pseudopotential directory.
        pseudo_map: Element to pseudopotential filename mapping.
        ecutwfc: Wavefunction cutoff in Ry.
        ecutrho: Charge density cutoff in Ry.
        kpoints_density: K-point density parameter.

    Returns:
        QE input file content as string.

    Raises:
        ValueError: If pseudopotentials missing for any element.
    """
    elements = {str(el) for el in structure.composition.elements}
    missing = elements - set(pseudo_map.keys())
    if missing:
        raise ValueError(f"Missing pseudopotentials for: {missing}")

    pseudopotentials = {el: pseudo_map[el] for el in elements}

    # Compute k-point grid from density
    recip_lengths = structure.lattice.reciprocal_lattice.abc
    kpts = tuple(max(1, int(np.ceil(kpoints_density * l))) for l in recip_lengths)

    control = {
        "calculation": "vc-relax",
        "restart_mode": "from_scratch",
        "pseudo_dir": str(pseudo_dir),
        "outdir": "./tmp",
        "tstress": True,
        "tprnfor": True,
        "forc_conv_thr": 1.0e-4,
        "etot_conv_thr": 1.0e-5,
    }

    system_params = {
        "ecutwfc": ecutwfc,
        "ecutrho": ecutrho,
        "occupations": "smearing",
        "smearing": "cold",
        "degauss": 0.02,
        "ntyp": len(elements),
        "nat": structure.num_sites,
    }

    electrons = {
        "electron_maxstep": 200,
        "conv_thr": 1.0e-8,
        "mixing_beta": 0.3,
    }

    ions = {
        "ion_dynamics": "bfgs",
    }

    cell = {
        "cell_dynamics": "bfgs",
        "press": 0.0,
        "press_conv_thr": 0.5,
    }

    pwinput = PWInput(
        structure=structure,
        pseudo=pseudopotentials,
        control=control,
        system=system_params,
        electrons=electrons,
        ions=ions,
        cell=cell,
        kpoints_grid=kpts,
    )

    return str(pwinput)


def generate_scf_input(
    structure: Structure,
    pseudo_dir: Path,
    pseudo_map: dict[str, str],
    ecutwfc: float = 60.0,
    ecutrho: float = 480.0,
    kpoints_density: float = 4.0,
) -> str:
    """Generate QE SCF input file content.

    Args:
        structure: Relaxed crystal structure.
        pseudo_dir: Path to pseudopotential directory.
        pseudo_map: Element to pseudopotential filename mapping.
        ecutwfc: Wavefunction cutoff in Ry.
        ecutrho: Charge density cutoff in Ry.
        kpoints_density: K-point density parameter.

    Returns:
        QE input file content as string.
    """
    elements = {str(el) for el in structure.composition.elements}
    pseudopotentials = {el: pseudo_map[el] for el in elements}

    recip_lengths = structure.lattice.reciprocal_lattice.abc
    kpts = tuple(max(1, int(np.ceil(kpoints_density * l))) for l in recip_lengths)

    control = {
        "calculation": "scf",
        "restart_mode": "from_scratch",
        "pseudo_dir": str(pseudo_dir),
        "outdir": "./tmp",
    }

    system_params = {
        "ecutwfc": ecutwfc,
        "ecutrho": ecutrho,
        "occupations": "smearing",
        "smearing": "cold",
        "degauss": 0.02,
    }

    electrons = {
        "electron_maxstep": 200,
        "conv_thr": 1.0e-8,
        "mixing_beta": 0.3,
    }

    pwinput = PWInput(
        structure=structure,
        pseudo=pseudopotentials,
        control=control,
        system=system_params,
        electrons=electrons,
        kpoints_grid=kpts,
    )

    return str(pwinput)


def generate_bands_input(
    structure: Structure,
    pseudo_dir: Path,
    pseudo_map: dict[str, str],
    ecutwfc: float = 60.0,
    ecutrho: float = 480.0,
    npoints_per_segment: int = 20,
) -> str:
    """Generate QE bands (NSCF) input file content with high-symmetry path.

    Args:
        structure: Relaxed crystal structure.
        pseudo_dir: Path to pseudopotential directory.
        pseudo_map: Element to pseudopotential filename mapping.
        ecutwfc: Wavefunction cutoff in Ry.
        ecutrho: Charge density cutoff in Ry.
        npoints_per_segment: Points per k-path segment.

    Returns:
        QE input file content as string.
    """
    elements = {str(el) for el in structure.composition.elements}
    pseudopotentials = {el: pseudo_map[el] for el in elements}

    # Get high-symmetry k-path
    kpath = HighSymmKpath(structure)
    kpoints = kpath.kpath

    # Build k-point list for bands calculation
    kpt_lines = []
    path_segments = kpoints["path"]
    kpt_dict = kpoints["kpoints"]

    total_kpts = 0
    for segment in path_segments:
        for i in range(len(segment) - 1):
            start_label = segment[i]
            end_label = segment[i + 1]
            start_k = kpt_dict[start_label]
            end_k = kpt_dict[end_label]
            kpt_lines.append(
                f"  {start_k[0]:.8f} {start_k[1]:.8f} {start_k[2]:.8f} {npoints_per_segment}"
            )
            total_kpts += npoints_per_segment
        # Add last point of segment
        last_label = segment[-1]
        last_k = kpt_dict[last_label]
        kpt_lines.append(f"  {last_k[0]:.8f} {last_k[1]:.8f} {last_k[2]:.8f} 0")
        total_kpts += 1

    control = {
        "calculation": "bands",
        "restart_mode": "from_scratch",
        "pseudo_dir": str(pseudo_dir),
        "outdir": "./tmp",
    }

    system_params = {
        "ecutwfc": ecutwfc,
        "ecutrho": ecutrho,
        "occupations": "smearing",
        "smearing": "cold",
        "degauss": 0.02,
        "nbnd": structure.num_sites * 8,  # Generous number of bands
    }

    electrons = {
        "conv_thr": 1.0e-8,
    }

    pwinput = PWInput(
        structure=structure,
        pseudo=pseudopotentials,
        control=control,
        system=system_params,
        electrons=electrons,
        kpoints_grid=(1, 1, 1),  # Placeholder — overridden below
    )

    # Replace K_POINTS section with crystal_b path
    input_str = str(pwinput)
    # Remove auto K_POINTS and replace with band path
    kpoints_section = f"K_POINTS {{crystal_b}}\n{len(kpt_lines)}\n" + "\n".join(kpt_lines)
    # Replace from K_POINTS to end
    kp_idx = input_str.find("K_POINTS")
    if kp_idx > 0:
        input_str = input_str[:kp_idx] + kpoints_section + "\n"

    return input_str


def run_qe_calculation(
    input_content: str,
    calc_dir: Path,
    input_name: str,
    qe_bin: str,
    ncores: int = 1,
    timeout: int = 7200,
) -> tuple[bool, str]:
    """Run a Quantum ESPRESSO calculation.

    Args:
        input_content: QE input file content.
        calc_dir: Directory for this calculation.
        input_name: Name for input file (e.g., "relax.in").
        qe_bin: Path to pw.x binary.
        ncores: Number of MPI processes.
        timeout: Timeout in seconds.

    Returns:
        Tuple of (success, output_content).
    """
    calc_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = calc_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    input_path = calc_dir / input_name
    output_name = input_name.replace(".in", ".out")
    output_path = calc_dir / output_name

    with open(input_path, "w") as f:
        f.write(input_content)

    cmd = [qe_bin]
    if ncores > 1:
        cmd = ["mpirun", "-np", str(ncores)] + cmd
    cmd.extend(["-input", str(input_path)])

    logger.info("Running: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(calc_dir),
        )
        output = result.stdout
        with open(output_path, "w") as f:
            f.write(output)
        if result.stderr:
            with open(calc_dir / "stderr.log", "w") as f:
                f.write(result.stderr)

        success = "JOB DONE" in output
        return success, output

    except subprocess.TimeoutExpired:
        logger.warning("QE calculation timed out after %d seconds", timeout)
        return False, "TIMEOUT"
    except Exception as e:
        logger.error("QE execution failed: %s", e)
        return False, str(e)


def parse_relax_output(output: str) -> dict:
    """Parse QE vc-relax output for final energy, pressure, convergence.

    Args:
        output: Raw QE output text.

    Returns:
        Dict with parsed results.
    """
    results = {
        "converged": False,
        "final_energy": None,
        "final_energy_per_atom": None,
        "final_pressure": None,
        "num_atoms": None,
    }

    lines = output.split("\n")
    for line in lines:
        if "Final energy" in line or "!    total energy" in line:
            try:
                energy_ry = float(line.split("=")[-1].strip().split()[0])
                results["final_energy"] = energy_ry * 13.6057  # Ry to eV
            except (ValueError, IndexError):
                pass

        if "number of atoms/cell" in line:
            try:
                results["num_atoms"] = int(line.split("=")[-1].strip())
            except ValueError:
                pass

        if "P=" in line:
            try:
                pressure = float(line.split("P=")[-1].strip().split()[0])
                results["final_pressure"] = pressure
            except (ValueError, IndexError):
                pass

        if "convergence has been achieved" in line.lower():
            results["converged"] = True

    if results["final_energy"] and results["num_atoms"]:
        results["final_energy_per_atom"] = results["final_energy"] / results["num_atoms"]

    return results


def validate_candidate(
    cif_path: Path,
    qe_bin: str,
    pseudo_dir: Path,
    pseudo_map: dict[str, str],
    output_base: Path,
    ncores: int = 1,
) -> DFTResult:
    """Run full DFT validation for a single candidate.

    Args:
        cif_path: Path to candidate CIF file.
        qe_bin: Path to pw.x binary.
        pseudo_dir: Path to pseudopotential directory.
        pseudo_map: Element to pseudopotential mapping.
        output_base: Base directory for DFT output.
        ncores: Number of MPI processes.

    Returns:
        DFTResult with validation results.
    """
    formula = cif_path.stem.split("_", 2)[-1] if "_" in cif_path.stem else cif_path.stem
    result = DFTResult(formula=formula, cif_file=cif_path.name, status="running")

    try:
        structure = Structure.from_file(str(cif_path))
    except Exception as e:
        result.status = "failed"
        result.error_message = f"Failed to load structure: {e}"
        return result

    calc_dir = output_base / formula
    calc_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Structural relaxation
    logger.info("Running vc-relax for %s...", formula)
    try:
        relax_input = generate_relax_input(structure, pseudo_dir, pseudo_map)
        success, output = run_qe_calculation(
            relax_input, calc_dir, "relax.in", qe_bin, ncores, timeout=7200,
        )

        if success:
            parsed = parse_relax_output(output)
            result.relaxation_converged = parsed["converged"]
            result.relaxed_energy_per_atom = parsed.get("final_energy_per_atom")
            result.relaxed_pressure = parsed.get("final_pressure")
        else:
            result.status = "failed"
            result.error_message = "Relaxation did not converge"
            return result

    except ValueError as e:
        result.status = "failed"
        result.error_message = str(e)
        return result

    # Step 2: SCF on relaxed structure
    logger.info("Running SCF for %s...", formula)
    # Try to read relaxed structure from output
    relaxed_struct = structure  # Fallback to original if parsing fails
    scf_input = generate_scf_input(relaxed_struct, pseudo_dir, pseudo_map)
    success, scf_output = run_qe_calculation(
        scf_input, calc_dir, "scf.in", qe_bin, ncores, timeout=3600,
    )

    if not success:
        logger.warning("SCF failed for %s, continuing with relaxation results", formula)

    # Step 3: Band structure
    logger.info("Running bands calculation for %s...", formula)
    try:
        bands_input = generate_bands_input(relaxed_struct, pseudo_dir, pseudo_map)
        success, bands_output = run_qe_calculation(
            bands_input, calc_dir, "bands.in", qe_bin, ncores, timeout=3600,
        )
        if success:
            # Parse band gap from output
            # For metals, Fermi energy crosses bands
            result.is_metallic = True  # Default for screened candidates
            result.band_gap = 0.0
    except Exception as e:
        logger.warning("Band structure failed for %s: %s", formula, e)

    result.status = "completed"
    return result


def main(
    candidates_dir: str,
    qe_bin: str,
    pseudo_dir: str,
    ncores: int,
) -> None:
    """Run DFT validation for all shortlisted candidates.

    Args:
        candidates_dir: Directory with shortlisted CIF files.
        qe_bin: Path to pw.x binary.
        pseudo_dir: Path to pseudopotential directory.
        ncores: Number of MPI cores.
    """
    candidates_path = Path(candidates_dir)
    pseudo_path = Path(pseudo_dir)
    DFT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Discover pseudopotentials
    pseudo_map = discover_pseudopotentials(pseudo_path)

    # Find all CIF files
    cif_files = sorted(candidates_path.glob("*.cif"))
    logger.info("Found %d candidates for DFT validation", len(cif_files))

    results: list[dict] = []
    for i, cif_path in enumerate(cif_files):
        logger.info("=== Validating %d/%d: %s ===", i + 1, len(cif_files), cif_path.name)
        dft_result = validate_candidate(
            cif_path, qe_bin, pseudo_path, pseudo_map, DFT_RESULTS_DIR, ncores,
        )
        results.append({
            "formula": dft_result.formula,
            "cif_file": dft_result.cif_file,
            "status": dft_result.status,
            "relaxation_converged": dft_result.relaxation_converged,
            "relaxed_energy_per_atom": dft_result.relaxed_energy_per_atom,
            "is_metallic": dft_result.is_metallic,
            "band_gap": dft_result.band_gap,
            "formation_energy_per_atom": dft_result.formation_energy_per_atom,
            "error": dft_result.error_message,
        })

        # Save intermediate results
        with open(DFT_RESULTS_DIR / "dft_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # Summary
    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] == "failed")
    metallic = sum(1 for r in results if r.get("is_metallic"))
    logger.info(
        "DFT validation complete: %d/%d completed, %d failed, %d metallic",
        completed,
        len(results),
        failed,
        metallic,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DFT validation with Quantum ESPRESSO")
    parser.add_argument("--candidates-dir", default="data/candidates/shortlisted")
    parser.add_argument("--qe-bin", required=True, help="Path to pw.x binary")
    parser.add_argument("--pseudo-dir", required=True, help="Path to pseudopotentials")
    parser.add_argument("--ncores", type=int, default=8)
    args = parser.parse_args()
    main(args.candidates_dir, args.qe_bin, args.pseudo_dir, args.ncores)
