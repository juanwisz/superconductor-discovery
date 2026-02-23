"""Quantum ESPRESSO output parsers and pseudopotential discovery.

Extracted from src/03_dft_validation.py for reuse by individual
DFT tools (qe_input, qe_run, qe_parse).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from pymatgen.core import Lattice, Structure

log = logging.getLogger(__name__)


def discover_pseudopotentials(pseudo_dir: Path) -> dict[str, str]:
    """Scan pseudopotential directory and map elements to UPF files.

    Args:
        pseudo_dir: Directory containing .UPF files.

    Returns:
        Dict mapping element symbol to pseudopotential filename.
    """
    pseudo_map: dict[str, str] = {}
    for f in pseudo_dir.iterdir():
        if f.suffix.lower() in (".upf", ".upf2"):
            element = f.name.split(".")[0].split("_")[0]
            if element.isalpha() and len(element) <= 2:
                element = element.capitalize()
                if element[0].isupper():
                    pseudo_map[element] = f.name
    log.info("Found pseudopotentials for %d elements", len(pseudo_map))
    return pseudo_map


def parse_relax_output(output: str) -> dict:
    """Parse QE vc-relax output for energy, pressure, convergence.

    Args:
        output: Raw QE output text.

    Returns:
        Dict with converged, final_energy (eV), final_energy_per_atom,
        final_pressure (kbar), num_atoms.
    """
    results: dict = {
        "converged": False,
        "final_energy": None,
        "final_energy_per_atom": None,
        "final_pressure": None,
        "num_atoms": None,
    }

    for line in output.split("\n"):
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


def parse_relaxed_structure(output: str, calc_dir: Path) -> Optional[Structure]:
    """Extract the final relaxed structure from QE vc-relax output.

    Tries pymatgen PWOutput first, then falls back to manual parsing
    of CELL_PARAMETERS and ATOMIC_POSITIONS blocks.

    Args:
        output: Raw QE output text.
        calc_dir: Directory where QE ran.

    Returns:
        Relaxed Structure, or None if parsing fails.
    """
    try:
        from pymatgen.io.pwscf import PWOutput
        relax_out = calc_dir / "relax.out"
        if relax_out.exists():
            pw_out = PWOutput(str(relax_out))
            if hasattr(pw_out, "final_structure") and pw_out.final_structure:
                return pw_out.final_structure
    except Exception:
        pass

    # Fallback: parse CELL_PARAMETERS and ATOMIC_POSITIONS
    lines = output.strip().split("\n")

    cell_start = None
    for i in range(len(lines) - 1, -1, -1):
        if "CELL_PARAMETERS" in lines[i]:
            cell_start = i
            break

    pos_start = None
    for i in range(len(lines) - 1, -1, -1):
        if "ATOMIC_POSITIONS" in lines[i]:
            pos_start = i
            break

    if cell_start is None or pos_start is None:
        return None

    try:
        cell_line = lines[cell_start]
        is_bohr = "bohr" in cell_line.lower()
        scale = 0.529177 if is_bohr else 1.0

        lattice = []
        for j in range(1, 4):
            vals = lines[cell_start + j].split()
            lattice.append([float(v) * scale for v in vals[:3]])

        is_crystal = "crystal" in lines[pos_start].lower()
        species = []
        coords = []
        for j in range(1, 1000):
            line = lines[pos_start + j].strip()
            if not line or line.startswith("End") or line.startswith("CELL"):
                break
            parts = line.split()
            if len(parts) >= 4:
                species.append(parts[0])
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

        lat = Lattice(lattice)
        return Structure(lat, species, coords, coords_are_cartesian=not is_crystal)
    except Exception as e:
        log.debug("Failed to parse relaxed structure: %s", e)
        return None


def parse_bands_output(output: str) -> dict:
    """Parse band structure output for Fermi energy and band gap.

    Args:
        output: Raw QE bands output text.

    Returns:
        Dict with fermi_energy (eV), band_gap (eV), is_metallic.
    """
    result: dict = {"fermi_energy": None, "band_gap": None, "is_metallic": None}

    for line in output.split("\n"):
        if "the Fermi energy is" in line:
            try:
                result["fermi_energy"] = float(line.split("is")[-1].split("ev")[0])
            except (ValueError, IndexError):
                pass

        if "highest occupied" in line and "lowest unoccupied" in line:
            try:
                parts = line.split(":")[-1].strip().split()
                vbm = float(parts[0])
                cbm = float(parts[1])
                result["band_gap"] = cbm - vbm
                result["is_metallic"] = (cbm - vbm) < 0.01
            except (ValueError, IndexError):
                pass

    if result["fermi_energy"] is not None and result["band_gap"] is None:
        result["is_metallic"] = True
        result["band_gap"] = 0.0

    return result


def parse_phonon_output(calc_dir: Path) -> dict:
    """Parse phonon frequencies from ph.x output.

    Checks for imaginary frequencies (dynamical instability).

    Args:
        calc_dir: Directory containing ph.out from ph.x.

    Returns:
        Dict with converged, has_imaginary, min_freq_cm1, all_freqs.
    """
    result: dict = {
        "converged": False,
        "has_imaginary": None,
        "min_freq_cm1": None,
        "all_freqs": [],
    }

    ph_out = calc_dir / "ph.out"
    if not ph_out.exists():
        return result

    content = ph_out.read_text()
    result["converged"] = "JOB DONE" in content

    freq_pattern = re.compile(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[cm-1\]")
    all_freqs = [float(m.group(1)) for m in freq_pattern.finditer(content)]

    omega_pattern = re.compile(r"omega\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[cm-1\]")
    all_freqs.extend(float(m.group(1)) for m in omega_pattern.finditer(content))

    if all_freqs:
        result["all_freqs"] = all_freqs
        result["min_freq_cm1"] = min(all_freqs)
        result["has_imaginary"] = any(f < -5.0 for f in all_freqs)

    return result
