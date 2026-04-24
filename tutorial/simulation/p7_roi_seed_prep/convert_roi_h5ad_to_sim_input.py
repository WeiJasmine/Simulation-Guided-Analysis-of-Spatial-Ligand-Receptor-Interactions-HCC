#!/usr/bin/env python3
"""
Convert an ROI .h5ad file into the simulation input format used in tutorial/simulation.

Outputs under --output_dir:
- reduced2_exp.txt               (space-delimited matrix with header row of gene names)
- pos.txt                        (comma-delimited x,y coordinates)
- ligand_recptor_pairs_sim.csv   (copied from --lr_pairs_csv)
- simulation_code.py             (optional, copied only if --copy_simulation_code is set)
- roi_obs_metadata.csv           (obs table for traceability)
- missing_lr_genes.txt           (if any LR genes are absent in ROI var_names)
- conversion_summary.json        (run metadata + shape stats)

This is designed to feed scripts such as run_auroc_validation.py / run_condition_*.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


DEFAULT_OBS_COORD_PAIRS: List[Tuple[str, str]] = [
    ("x", "y"),
    ("X", "Y"),
    ("array_row", "array_col"),
    ("row", "col"),
    ("pxl_row_in_fullres", "pxl_col_in_fullres"),
]


def _ordered_unique(values: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for v in values:
        s = str(v).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _read_lr_genes(lr_pairs_csv: Path) -> List[str]:
    pair_df = pd.read_csv(lr_pairs_csv, index_col=0)
    genes: List[str] = []
    for col in ("L", "R1", "R2"):
        if col in pair_df.columns:
            genes.extend(pair_df[col].dropna().astype(str).tolist())
    out = _ordered_unique(genes)
    if not out:
        raise RuntimeError(f"No LR genes parsed from {lr_pairs_csv}")
    return out


def _select_expression_matrix(adata: ad.AnnData, layer: str | None):
    if layer is None:
        return adata.X, "X"
    if layer not in adata.layers:
        raise KeyError(f"Layer '{layer}' not found. Available: {list(adata.layers.keys())}")
    return adata.layers[layer], f"layer:{layer}"


def _extract_coords(
    adata: ad.AnnData,
    spatial_key: str,
    obs_coord_cols: Sequence[Tuple[str, str]],
) -> Tuple[np.ndarray, str]:
    if spatial_key in adata.obsm:
        arr = np.asarray(adata.obsm[spatial_key])
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"obsm['{spatial_key}'] has invalid shape {arr.shape}; expected (n_cells, >=2)")
        return arr[:, :2].astype(float, copy=False), f"obsm:{spatial_key}"

    for c1, c2 in obs_coord_cols:
        if c1 in adata.obs.columns and c2 in adata.obs.columns:
            arr = adata.obs.loc[:, [c1, c2]].to_numpy(dtype=float)
            return arr, f"obs:{c1},{c2}"

    tried_pairs = [f"{a},{b}" for a, b in obs_coord_cols]
    raise KeyError(
        "No spatial coordinates found. Checked obsm key "
        f"'{spatial_key}' and obs pairs {tried_pairs}."
    )


def _build_output_matrix(
    matrix,
    input_genes: Sequence[str],
    output_genes: Sequence[str],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Build dense output matrix aligned to output_genes order.

    Returns:
      dense_matrix (n_cells, n_output_genes)
      present_genes
      missing_genes
    """
    gene_to_idx = {g: i for i, g in enumerate(input_genes)}
    present = [g for g in output_genes if g in gene_to_idx]
    missing = [g for g in output_genes if g not in gene_to_idx]

    n_cells = matrix.shape[0]
    out = np.zeros((n_cells, len(output_genes)), dtype=np.float32)

    if present:
        in_idx = [gene_to_idx[g] for g in present]
        if sparse.issparse(matrix):
            block = matrix[:, in_idx].toarray()
        else:
            block = np.asarray(matrix[:, in_idx])
        block = np.asarray(block, dtype=np.float32)

        output_gene_pos = {g: i for i, g in enumerate(output_genes)}
        out_idx = [output_gene_pos[g] for g in present]
        out[:, out_idx] = block

    return out, present, missing


def _write_reduced2(path: Path, genes: Sequence[str], matrix: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(" ".join(genes) + "\n")
        np.savetxt(f, matrix, delimiter=" ", fmt="%.7g")


def _parse_obs_coord_arg(raw: str) -> List[Tuple[str, str]]:
    raw = (raw or "").strip()
    if not raw:
        return list(DEFAULT_OBS_COORD_PAIRS)
    out: List[Tuple[str, str]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [x.strip() for x in item.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                "Invalid --obs_coord_cols format. Use 'x,y;array_row,array_col' style."
            )
        out.append((parts[0], parts[1]))
    return out


def _default_lr_csv() -> Path:
    this = Path(__file__).resolve()
    return this.parents[1] / "simulation" / "ligand_recptor_pairs_sim.csv"


def _default_sim_code() -> Path:
    this = Path(__file__).resolve()
    return this.parents[1] / "simulation" / "simulation_code.py"


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert ROI .h5ad into simulation input files")
    ap.add_argument("--h5ad", required=True, help="Path to ROI .h5ad")
    ap.add_argument("--output_dir", required=True, help="Directory to write simulation-formatted files")
    ap.add_argument(
        "--lr_pairs_csv",
        default=str(_default_lr_csv()),
        help="Path to ligand_recptor_pairs_sim.csv (copied to output and used for lr_only mode)",
    )
    ap.add_argument(
        "--simulation_code_path",
        default=str(_default_sim_code()),
        help="Path to simulation_code.py (used only with --copy_simulation_code)",
    )
    ap.add_argument(
        "--copy_simulation_code",
        action="store_true",
        help="Copy simulation_code.py into output_dir (default: off, to avoid touching existing run code)",
    )
    ap.add_argument(
        "--gene_mode",
        choices=["lr_only", "all"],
        default="lr_only",
        help="lr_only: export LR genes (fill missing with zeros). all: export all genes from ROI.",
    )
    ap.add_argument(
        "--layer",
        default=None,
        help="Optional AnnData layer name to use instead of X",
    )
    ap.add_argument(
        "--spatial_key",
        default="spatial",
        help="AnnData obsm key for coordinates (default: spatial)",
    )
    ap.add_argument(
        "--obs_coord_cols",
        default="",
        help="Fallback obs coordinate pairs: 'x,y;array_row,array_col'",
    )
    args = ap.parse_args()

    h5ad_path = Path(args.h5ad).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    lr_csv = Path(args.lr_pairs_csv).expanduser().resolve()
    sim_code_path = Path(args.simulation_code_path).expanduser().resolve()

    if not h5ad_path.exists():
        raise FileNotFoundError(f"Input h5ad not found: {h5ad_path}")
    if not lr_csv.exists():
        raise FileNotFoundError(f"LR pairs csv not found: {lr_csv}")
    if args.copy_simulation_code and not sim_code_path.exists():
        raise FileNotFoundError(f"simulation_code.py not found: {sim_code_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(h5ad_path)
    matrix, expr_source = _select_expression_matrix(adata, args.layer)
    input_genes = [str(g) for g in adata.var_names]

    obs_coord_pairs = _parse_obs_coord_arg(args.obs_coord_cols)
    coords, coord_source = _extract_coords(
        adata=adata,
        spatial_key=args.spatial_key,
        obs_coord_cols=obs_coord_pairs,
    )

    if coords.shape[0] != adata.n_obs:
        raise RuntimeError(
            f"Coordinate row count mismatch: coords={coords.shape[0]} vs cells={adata.n_obs}"
        )

    if args.gene_mode == "lr_only":
        output_genes = _read_lr_genes(lr_csv)
        out_matrix, present_genes, missing_genes = _build_output_matrix(
            matrix=matrix,
            input_genes=input_genes,
            output_genes=output_genes,
        )
    else:
        output_genes = input_genes
        if sparse.issparse(matrix):
            out_matrix = matrix.toarray().astype(np.float32, copy=False)
        else:
            out_matrix = np.asarray(matrix, dtype=np.float32)
        present_genes = list(output_genes)
        missing_genes = []

    reduced2_path = out_dir / "reduced2_exp.txt"
    pos_path = out_dir / "pos.txt"
    lr_out = out_dir / "ligand_recptor_pairs_sim.csv"
    sim_code_out = out_dir / "simulation_code.py"

    _write_reduced2(reduced2_path, output_genes, out_matrix)
    np.savetxt(pos_path, coords, delimiter=",", fmt="%.7g")
    shutil.copy2(lr_csv, lr_out)
    if args.copy_simulation_code:
        shutil.copy2(sim_code_path, sim_code_out)

    obs_meta_path = out_dir / "roi_obs_metadata.csv"
    adata.obs.to_csv(obs_meta_path)

    missing_path = out_dir / "missing_lr_genes.txt"
    if missing_genes:
        missing_path.write_text("\n".join(missing_genes) + "\n", encoding="utf-8")
    elif missing_path.exists():
        missing_path.unlink()

    summary = {
        "input_h5ad": str(h5ad_path),
        "output_dir": str(out_dir),
        "expr_source": expr_source,
        "coord_source": coord_source,
        "n_cells": int(adata.n_obs),
        "n_input_genes": int(len(input_genes)),
        "gene_mode": args.gene_mode,
        "n_output_genes": int(len(output_genes)),
        "n_present_output_genes": int(len(present_genes)),
        "n_missing_output_genes": int(len(missing_genes)),
        "missing_output_genes_preview": missing_genes[:30],
        "files": {
            "reduced2_exp": str(reduced2_path),
            "pos": str(pos_path),
            "lr_pairs": str(lr_out),
            "simulation_code": str(sim_code_out) if args.copy_simulation_code else "",
            "obs_metadata": str(obs_meta_path),
            "missing_lr_genes": str(missing_path) if missing_genes else "",
        },
    }

    summary_path = out_dir / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[INFO] Conversion completed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
