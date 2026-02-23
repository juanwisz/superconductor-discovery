"""Run a Quantum ESPRESSO calculation.

Executes pw.x or ph.x on a prepared input file.

Usage:
    python -m src.tools.qe_run --input relax.in --binary external/q-e-qe-7.4/bin/pw.x --ncores 8
    python -m src.tools.qe_run --input ph.in --binary external/q-e-qe-7.4/bin/ph.x --timeout 14400
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
log = logging.getLogger(__name__)


def run(
    input_file: Path, binary: Path, ncores: int = 1, timeout: int = 7200,
) -> dict:
    """Run a QE calculation.

    Args:
        input_file: Path to QE input file (.in).
        binary: Path to pw.x or ph.x binary.
        ncores: Number of MPI processes.
        timeout: Timeout in seconds.

    Returns:
        Dict with input_file, output_file, success, elapsed_seconds.
    """
    calc_dir = input_file.parent
    output_name = input_file.name.replace(".in", ".out")
    output_file = calc_dir / output_name

    # Ensure tmp directory exists
    (calc_dir / "tmp").mkdir(exist_ok=True)

    cmd = [str(binary)]
    if ncores > 1:
        cmd = ["mpirun", "-np", str(ncores)] + cmd
    cmd.extend(["-input", str(input_file)])

    log.info("Running: %s", " ".join(cmd))
    log.info("Working directory: %s", calc_dir)

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout, cwd=str(calc_dir),
        )
        output = result.stdout
        output_file.write_text(output)
        if result.stderr:
            (calc_dir / "stderr.log").write_text(result.stderr)

        success = "JOB DONE" in output
        elapsed = time.time() - t0

        log.info("Finished in %.1f s — %s", elapsed, "SUCCESS" if success else "FAILED")

        return {
            "input_file": str(input_file),
            "output_file": str(output_file),
            "success": success,
            "elapsed_seconds": round(elapsed, 1),
        }

    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        log.warning("Timed out after %d s", timeout)
        return {
            "input_file": str(input_file),
            "output_file": None,
            "success": False,
            "elapsed_seconds": round(elapsed, 1),
            "error": f"timeout after {timeout}s",
        }
    except FileNotFoundError:
        return {
            "input_file": str(input_file),
            "output_file": None,
            "success": False,
            "elapsed_seconds": 0,
            "error": f"binary not found: {binary}",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QE calculation")
    parser.add_argument("--input", type=Path, required=True, help="QE input file")
    parser.add_argument("--binary", type=Path, required=True, help="Path to pw.x or ph.x")
    parser.add_argument("--ncores", type=int, default=1, help="MPI processes")
    parser.add_argument("--timeout", type=int, default=7200, help="Timeout in seconds")
    args = parser.parse_args()

    result = run(args.input, args.binary, ncores=args.ncores, timeout=args.timeout)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
