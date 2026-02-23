"""MEGNet band gap prediction tool.

Predicts band gap using MEGNet-MP-2019.4.1-BandGap-mfi (multi-fidelity).
The MFI model requires manual graph construction with a state_attr tensor.

Usage:
    python -m src.tools.predict_bandgap data/candidates/SrAl2_relaxed.cif
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

os.environ["MATGL_BACKEND"] = "DGL"

from pathlib import Path

import torch
from pymatgen.core import Structure

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
log = logging.getLogger(__name__)


def predict(cif_path: Path, fidelity: int = 0) -> dict:
    """Predict band gap for a structure.

    Args:
        cif_path: Path to CIF file.
        fidelity: Fidelity index (0=PBE, 1=GLLB-SC, 2=HSE, 3=SCAN).

    Returns:
        Dict with formula, bandgap_ev, model, fidelity.
    """
    import matgl
    from matgl.ext._pymatgen_dgl import Structure2Graph
    from matgl.graph._compute_dgl import compute_pair_vector_and_distance

    structure = Structure.from_file(str(cif_path))
    formula = structure.composition.reduced_formula

    log.info("Predicting band gap for %s (fidelity=%d)...", formula, fidelity)

    wrapper = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
    model = wrapper.model
    graph_converter = Structure2Graph(
        element_types=model.element_types, cutoff=model.cutoff,
    )

    g, lat, _ = graph_converter.get_graph(structure)
    g.edata["pbc_offshift"] = torch.matmul(g.edata["pbc_offset"], lat[0])
    g.ndata["pos"] = g.ndata["frac_coords"] @ lat[0]
    _, bond_dist = compute_pair_vector_and_distance(g)
    g.edata["edge_attr"] = model.bond_expansion(bond_dist)

    state_attr = torch.tensor([fidelity]).long()
    raw = model(g=g, state_attr=state_attr).detach()
    gap = float(wrapper.transformer.inverse_transform(raw))

    return {
        "formula": formula,
        "bandgap_ev": round(gap, 6),
        "model": "MEGNet-MP-2019.4.1-BandGap-mfi",
        "fidelity": fidelity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MEGNet band gap prediction")
    parser.add_argument("cif", type=Path, help="Input CIF file")
    parser.add_argument("--fidelity", type=int, default=0, help="Fidelity index (0=PBE)")
    args = parser.parse_args()

    result = predict(args.cif, fidelity=args.fidelity)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
