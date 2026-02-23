"""Check candidate formulas against superconductor databases.

Thin CLI wrapper around src.check_novelty.check_novelty().
ALWAYS also web-search "[formula] superconductor" — DB checks have gaps.

Usage:
    python -m src.tools.check_novelty --formula "Nb3Sn,V3In,SrAl2"
"""
from __future__ import annotations

import argparse
import json
import sys

from src.check_novelty import check_novelty


def check(formulas: list[str]) -> dict:
    """Check formulas against all reference databases.

    Args:
        formulas: List of chemical formulas.

    Returns:
        Dict with results list, each containing formula, is_novel,
        max_known_tc_K, num_matches, databases_matched.
    """
    reports = check_novelty(formulas)

    results = []
    for report in reports:
        databases_matched = list({m.database for m in report.matches})
        results.append({
            "formula": report.formula,
            "reduced_formula": report.reduced_formula,
            "is_novel": report.is_novel,
            "max_known_tc_K": report.max_known_tc,
            "num_matches": len(report.matches),
            "databases_matched": databases_matched,
        })

    return {"results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check material novelty")
    parser.add_argument("--formula", required=True,
                        help="Comma-separated formulas to check")
    args = parser.parse_args()

    formulas = [f.strip() for f in args.formula.split(",")]
    result = check(formulas)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
