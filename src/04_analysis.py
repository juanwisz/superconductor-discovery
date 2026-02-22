"""Phase 4: Analysis and figure generation.

Compiles results from ML screening and DFT validation into
publication-quality figures and a structured dataset.

Generates:
  1. Screening funnel diagram
  2. Crystal structures of top candidates
  3. Band structure and DOS plots
  4. Tc prediction scatter plots
  5. Convex hull stability diagrams

Usage:
    python src/04_analysis.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.core import Structure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/04_analysis.log"),
    ],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
ML_RESULTS_DIR = PROJECT_ROOT / "data" / "ml_predictions"
DFT_RESULTS_DIR = PROJECT_ROOT / "data" / "dft_results"

# Publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_screening_funnel(
    stage_counts: dict[str, int],
    output_path: Path,
) -> None:
    """Plot the screening funnel showing candidates at each filter stage.

    Args:
        stage_counts: Dict mapping stage name to number of candidates.
        output_path: Where to save the figure.
    """
    stages = list(stage_counts.keys())
    counts = list(stage_counts.values())

    fig, ax = plt.subplots(figsize=(8, 5))

    # Horizontal bar chart (funnel effect)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(stages)))
    bars = ax.barh(range(len(stages)), counts, color=colors, edgecolor="white", linewidth=0.5)

    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Candidates")
    ax.set_title("Superconductor Screening Funnel")

    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width() + max(counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            fontsize=10,
        )

    ax.set_xlim(0, max(counts) * 1.15)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved screening funnel: %s", output_path)


def plot_tc_distribution(
    tc_values: list[float],
    output_path: Path,
) -> None:
    """Plot distribution of predicted Tc values for shortlisted candidates.

    Args:
        tc_values: List of predicted Tc values in Kelvin.
        output_path: Where to save the figure.
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(tc_values, bins=30, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(x=5.0, color="red", linestyle="--", linewidth=1.5, label="Tc = 5 K threshold")
    ax.set_xlabel("Predicted $T_c$ (K)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of ML-Predicted $T_c$ for Shortlisted Candidates")
    ax.legend()

    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved Tc distribution: %s", output_path)


def plot_formation_energy_vs_tc(
    formation_energies: list[float],
    tc_values: list[float],
    formulas: list[str],
    output_path: Path,
) -> None:
    """Scatter plot of formation energy vs predicted Tc.

    Args:
        formation_energies: Formation energies in eV/atom.
        tc_values: Predicted Tc in Kelvin.
        formulas: Chemical formulas for labeling.
        output_path: Where to save the figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        formation_energies,
        tc_values,
        c=tc_values,
        cmap="coolwarm",
        s=40,
        alpha=0.7,
        edgecolors="black",
        linewidth=0.3,
    )
    cbar = plt.colorbar(scatter, ax=ax, label="Predicted $T_c$ (K)")

    ax.axhline(y=5.0, color="gray", linestyle="--", alpha=0.5, label="$T_c$ = 5 K")
    ax.axvline(x=0.0, color="gray", linestyle=":", alpha=0.5, label="$E_f$ = 0")

    ax.set_xlabel("Formation Energy (eV/atom)")
    ax.set_ylabel("Predicted $T_c$ (K)")
    ax.set_title("Formation Energy vs. Superconducting $T_c$")
    ax.legend(loc="upper right")

    # Label top candidates
    if len(tc_values) > 0:
        sorted_indices = np.argsort(tc_values)[-5:]  # Top 5
        for idx in sorted_indices:
            ax.annotate(
                formulas[idx],
                (formation_energies[idx], tc_values[idx]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7,
                alpha=0.8,
            )

    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved Ef vs Tc plot: %s", output_path)


def plot_element_frequency(
    formulas: list[str],
    output_path: Path,
) -> None:
    """Plot frequency of elements in shortlisted candidates.

    Args:
        formulas: List of chemical formulas.
        output_path: Where to save the figure.
    """
    from pymatgen.core import Composition

    element_counts: dict[str, int] = {}
    for formula in formulas:
        comp = Composition(formula)
        for el in comp.elements:
            el_str = str(el)
            element_counts[el_str] = element_counts.get(el_str, 0) + 1

    # Sort by count
    sorted_elements = sorted(element_counts.items(), key=lambda x: x[1], reverse=True)
    elements = [e[0] for e in sorted_elements[:20]]
    counts = [e[1] for e in sorted_elements[:20]]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(elements, counts, color="#2ecc71", edgecolor="white")
    ax.set_xlabel("Element")
    ax.set_ylabel("Frequency in Shortlisted Candidates")
    ax.set_title("Element Distribution in Predicted Superconductors")
    plt.xticks(rotation=45)

    fig.savefig(output_path)
    plt.close(fig)
    logger.info("Saved element frequency: %s", output_path)


def generate_summary_table(
    results: list[dict],
    output_path: Path,
) -> None:
    """Generate a summary table of top candidates as LaTeX.

    Args:
        results: List of result dicts with all screening/DFT data.
        output_path: Where to save the LaTeX table.
    """
    # Sort by Tc
    sorted_results = sorted(
        [r for r in results if r.get("predicted_tc")],
        key=lambda x: x["predicted_tc"],
        reverse=True,
    )[:20]

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Top 20 predicted superconductor candidates ranked by $T_c$.}",
        r"\label{tab:candidates}",
        r"\begin{tabular}{lccccc}",
        r"\hline",
        r"Formula & Parent & $T_c^{\mathrm{ML}}$ (K) & $E_f$ (eV/atom) & $E_g$ (eV) & DFT Status \\",
        r"\hline",
    ]

    for r in sorted_results:
        tc = f"{r['predicted_tc']:.1f}" if r.get("predicted_tc") else "—"
        ef = f"{r.get('formation_energy', 0):.3f}" if r.get("formation_energy") is not None else "—"
        eg = f"{r.get('predicted_bandgap', 0):.2f}" if r.get("predicted_bandgap") is not None else "—"
        status = r.get("dft_status", "pending")
        lines.append(
            f"  {r['formula']} & {r.get('parent_mp_id', '—')} & {tc} & {ef} & {eg} & {status} \\\\"
        )

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    logger.info("Saved summary table: %s", output_path)


def main() -> None:
    """Run analysis and generate all figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paper_figs = PROJECT_ROOT / "paper" / "figures"
    paper_figs.mkdir(parents=True, exist_ok=True)

    # Load ML screening results
    screening_path = ML_RESULTS_DIR / "screening_all.json"
    if not screening_path.exists():
        logger.warning("No screening results found at %s", screening_path)
        return

    with open(screening_path) as f:
        all_results = json.load(f)

    passed_path = ML_RESULTS_DIR / "screening_passed.json"
    with open(passed_path) as f:
        passed_results = json.load(f)

    logger.info("Loaded %d total, %d passed results", len(all_results), len(passed_results))

    # 1. Screening funnel
    total = len(all_results)
    passed_ef = sum(1 for r in all_results if r.get("passed_ef"))
    passed_bg = sum(1 for r in all_results if r.get("passed_bandgap"))
    passed_tc = sum(1 for r in all_results if r.get("passed_tc"))
    passed_novel = sum(1 for r in all_results if r.get("passed_novelty"))

    funnel = {
        "Initial candidates": total,
        "After formation energy filter": passed_ef,
        "After band gap filter": passed_bg,
        "After Tc > 5K filter": passed_tc,
        "After novelty check": passed_novel,
    }
    plot_screening_funnel(funnel, FIGURES_DIR / "screening_funnel.png")
    plot_screening_funnel(funnel, paper_figs / "screening_funnel.pdf")

    # 2. Tc distribution
    tc_values = [r["predicted_tc"] for r in passed_results if r.get("predicted_tc")]
    if tc_values:
        plot_tc_distribution(tc_values, FIGURES_DIR / "tc_distribution.png")
        plot_tc_distribution(tc_values, paper_figs / "tc_distribution.pdf")

    # 3. Formation energy vs Tc
    ef_vals = [r.get("formation_energy", 0) for r in passed_results]
    tc_vals = [r.get("predicted_tc", 0) for r in passed_results]
    formulas = [r["formula"] for r in passed_results]
    if ef_vals and tc_vals:
        plot_formation_energy_vs_tc(ef_vals, tc_vals, formulas, FIGURES_DIR / "ef_vs_tc.png")
        plot_formation_energy_vs_tc(ef_vals, tc_vals, formulas, paper_figs / "ef_vs_tc.pdf")

    # 4. Element frequency
    if formulas:
        plot_element_frequency(formulas, FIGURES_DIR / "element_frequency.png")
        plot_element_frequency(formulas, paper_figs / "element_frequency.pdf")

    # 5. Summary table
    generate_summary_table(passed_results, paper_figs / "candidates_table.tex")

    # Load DFT results if available
    dft_path = DFT_RESULTS_DIR / "dft_results.json"
    if dft_path.exists():
        with open(dft_path) as f:
            dft_results = json.load(f)
        logger.info("Loaded %d DFT results", len(dft_results))

    logger.info("Analysis complete. Figures saved to %s and %s", FIGURES_DIR, paper_figs)


if __name__ == "__main__":
    main()
