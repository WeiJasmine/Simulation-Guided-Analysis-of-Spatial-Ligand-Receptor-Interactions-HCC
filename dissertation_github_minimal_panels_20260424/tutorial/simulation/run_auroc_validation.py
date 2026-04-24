#!/usr/bin/env python3
"""
Minimal AUROC validation wrapper for the SpatialDM tutorial simulation.

Workflow:
1) Run simulation_code.py for each interaction_size.
2) Build an AnnData object by replacing the target ligand expression with simulated phenotype.
3) Run SpatialDM global detection over all candidate LR pairs.
4) Score each pair using -log10(permutation p-value).
5) Label the simulated LR pair as positive, all others as negative.
6) Compute AUROC and save summary table + plot.
"""

import argparse
import os
import re
import random
import subprocess
import sys
import shutil
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score


def _ensure_repo_imports() -> None:
    """Make sure local repo packages (spatialdm) are importable."""
    this_file = Path(__file__).resolve()
    repo_root = this_file.parents[2]  # SpatialDM-main
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


_ensure_repo_imports()
import anndata as ad  # noqa: E402
import spatialdm as sdm  # noqa: E402


def set_global_seed(seed: int, context: str) -> None:
    """Set deterministic seeds for numpy/python random."""
    np.random.seed(seed)
    random.seed(seed)
    print(f"[DEBUG] seed set ({context}): {seed}")


def array_md5(arr: np.ndarray) -> str:
    arr_c = np.ascontiguousarray(arr)
    return hashlib.md5(arr_c.view(np.uint8)).hexdigest()


def _debug_df(name: str, path: Path, df: pd.DataFrame) -> None:
    print(f"[DEBUG] {name} path: {path}")
    print(f"[DEBUG] {name} shape: {df.shape}")
    print(f"[DEBUG] {name} columns(head): {list(df.columns[:8])}")
    print(f"[DEBUG] {name} first 3 rows:")
    print(df.iloc[:3, : min(df.shape[1], 8)].to_string(index=True))


def _debug_array(name: str, path: Path, arr: np.ndarray) -> None:
    print(f"[DEBUG] {name} path: {path}")
    print(f"[DEBUG] {name} shape: {arr.shape}")
    print(f"[DEBUG] {name} first 3 rows:")
    if arr.ndim == 1:
        print(arr[:3])
    else:
        print(arr[:3, : min(arr.shape[1], 8)])


def load_expression(data_dir: Path) -> Tuple[np.ndarray, List[str]]:
    expr_path = data_dir / "reduced2_exp.txt"
    # Backward-compatible loader:
    # - old/original format: tab-delimited with leading index column
    # - newer/adapted format: space-delimited matrix with header row only
    raw = pd.read_csv(expr_path, sep=None, engine="python")
    if raw.shape[1] == 1:
        raw = pd.read_csv(expr_path, delim_whitespace=True)

    expr_df = raw.copy()
    # Drop common index-like unnamed column.
    if expr_df.columns.size > 0 and str(expr_df.columns[0]).lower().startswith("unnamed"):
        expr_df = expr_df.iloc[:, 1:].copy()

    # If first column still looks like labels (non-numeric), drop it.
    first_col_num = pd.to_numeric(expr_df.iloc[:, 0], errors="coerce")
    if first_col_num.isna().any() and expr_df.shape[1] > 1:
        expr_df = expr_df.iloc[:, 1:].copy()

    expr_df = expr_df.apply(pd.to_numeric, errors="coerce")
    if expr_df.isna().all().all():
        raise ValueError(f"Could not parse numeric expression matrix from {expr_path}")
    expr_df = expr_df.fillna(0.0)

    _debug_df("expression_df", expr_path, expr_df)
    X = expr_df.to_numpy(dtype=float)
    genes = [str(c) for c in expr_df.columns]
    _debug_array("expression_array", expr_path, X)
    return X, genes


def load_positions(data_dir: Path) -> np.ndarray:
    pos_path = data_dir / "pos.txt"
    # Backward-compatible position loader: comma or whitespace delimiters.
    for kwargs in [{"delimiter": ","}, {"delimiter": None}]:
        try:
            pos = np.loadtxt(pos_path, **kwargs)
            if pos.ndim == 1:
                pos = pos.reshape(-1, 2)
            _debug_array("positions", pos_path, pos)
            return pos
        except Exception:
            continue
    raise ValueError(f"Could not parse position file: {pos_path}")


def run_simulation(
    data_dir: Path,
    output_dir: Path,
    pair_index: int,
    bootstrap_idx: int,
    interaction_size: float,
    seed: int,
) -> np.ndarray:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(data_dir / "simulation_code.py"),
        "--data_dir",
        str(data_dir),
        "--output_dir",
        str(output_dir),
        "--pair_index",
        str(pair_index),
        "--bootstrap_idx",
        str(bootstrap_idx),
        "--normalization",
        "quantile",
        "--interactions_size",
        str(interaction_size),
    ]
    env = os.environ.copy()
    env.setdefault("NUMBA_DISABLE_JIT", "1")
    # Seed the child simulation process deterministically for reproducible debugging.
    env["SIM_SEED"] = str(seed)
    env["PYTHONHASHSEED"] = str(seed)
    log_path = output_dir / "simulation.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Simulation failed for interaction_size={interaction_size}. See {log_path}")

    sim_files = sorted(output_dir.glob("*_sim.npy"))
    if not sim_files:
        raise FileNotFoundError(f"No *_sim.npy generated in {output_dir}")
    sim = np.load(sim_files[0])
    print(
        f"[DEBUG] simulation output stats: shape={sim.shape}, min={np.min(sim):.6g}, "
        f"max={np.max(sim):.6g}, mean={np.mean(sim):.6g}, std={np.std(sim):.6g}, md5={array_md5(sim)}"
    )
    return sim


def prepare_work_data_dir(data_dir: Path, work_data_dir: Path, target_ligand: str, target_receptor: str) -> Path:
    """
    Build a simulation-code-compatible local work data directory:
    - reduced2_exp.txt as space-delimited numeric matrix with header
    - pos.txt as CSV
    - synchronized row counts between expression and position
    If target genes are missing, fall back to synthetic baseline expression.
    """
    X, genes = load_expression(data_dir)
    pos = load_positions(data_dir)

    work_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_dir / "simulation_code.py", work_data_dir / "simulation_code.py")
    shutil.copy2(data_dir / "ligand_recptor_pairs_sim.csv", work_data_dir / "ligand_recptor_pairs_sim.csv")

    pair_db = pd.read_csv(data_dir / "ligand_recptor_pairs_sim.csv", index_col=0)
    has_target = (target_ligand in genes) and (target_receptor in genes)

    if has_target:
        n_cells = min(X.shape[0], pos.shape[0])
        if X.shape[0] != pos.shape[0]:
            print(
                f"[WARN] Expression/position row mismatch in source files: "
                f"expr={X.shape[0]}, pos={pos.shape[0]}. Trimming both to {n_cells} rows."
            )
        expr = X[:n_cells, :]
        genes_out = genes
        pos_out = pos[:n_cells, :]
    else:
        all_genes = sorted(
            set(pair_db["L"].dropna().astype(str))
            | set(pair_db["R1"].dropna().astype(str))
            | set(pair_db["R2"].dropna().astype(str))
        )
        n_cells = pos.shape[0]
        rng = np.random.default_rng(42)
        expr = rng.uniform(0.0, 1.0, size=(n_cells, len(all_genes)))
        genes_out = all_genes
        pos_out = pos
        print(
            f"[WARN] Target receptor {target_receptor} missing in source expression file. "
            f"Built synthetic baseline expression in {work_data_dir}"
        )

    _debug_array("work_expression_array", work_data_dir / "reduced2_exp.txt", expr)
    _debug_array("work_positions_array", work_data_dir / "pos.txt", pos_out)

    expr_path = work_data_dir / "reduced2_exp.txt"
    with open(expr_path, "w", encoding="utf-8") as f:
        f.write(" ".join(genes_out) + "\n")
        np.savetxt(f, expr, delimiter=" ")
    np.savetxt(work_data_dir / "pos.txt", pos_out, delimiter=",")

    print(f"[INFO] Prepared simulation-compatible work data dir: {work_data_dir}")
    return work_data_dir


def make_adata_with_simulated_ligand(
    data_dir: Path,
    sim_values: np.ndarray,
    target_ligand: str,
) -> ad.AnnData:
    X, genes = load_expression(data_dir)
    X = np.asarray(X, dtype=float)
    sim_values = np.asarray(sim_values, dtype=float).reshape(-1)
    if X.shape[0] != sim_values.shape[0]:
        raise ValueError(f"Cell count mismatch: expression={X.shape[0]} simulation={sim_values.shape[0]}")

    if target_ligand not in genes:
        raise ValueError(f"Target ligand {target_ligand} not found in expression matrix header")

    # SpatialDM expects non-negative expression-like values.
    # Keep the simulated signal pattern while shifting to non-negative range.
    sim_nonneg = sim_values - np.nanmin(sim_values)
    sim_nonneg = sim_nonneg + 1e-8

    ligand_idx = genes.index(target_ligand)
    X[:, ligand_idx] = sim_nonneg

    pos = load_positions(data_dir)
    if pos.shape[0] != X.shape[0]:
        raise ValueError(f"Position row mismatch: positions={pos.shape[0]} expression={X.shape[0]}")

    adata = ad.AnnData(X=X)
    adata.var_names = pd.Index(genes)
    adata.obs_names = pd.Index([f"cell_{i}" for i in range(X.shape[0])])
    adata.obsm["spatial"] = pos
    return adata


def run_spatialdm_and_scores(
    adata: ad.AnnData,
    n_perm: int,
    target_ligand: str,
    target_receptors: List[str],
    seed: int,
) -> Tuple[pd.DataFrame, float, int]:
    """
    Run real SpatialDM global detection and return:
    - DataFrame of pair scores/labels
    - AUROC
    - number of positive pairs found
    """
    # Detection pipeline (global): Moran + permutation p-values.
    set_global_seed(seed, "spatialdm_global")
    sdm.weight_matrix(adata, l=1.2, cutoff=0.2, single_cell=False)
    sdm.extract_lr(adata, "human", min_cell=0, datahost="package")
    sdm.spatialdm_global(adata, n_perm=n_perm, method="both", nproc=1)

    global_res = adata.uns["global_res"].copy()
    if "perm_pval" not in global_res.columns:
        raise RuntimeError("SpatialDM global output missing perm_pval; cannot compute AUROC score")

    scored = pd.DataFrame(
        {
            "pair_id": global_res.index.astype(str),
            "perm_pval": global_res["perm_pval"].astype(float).values,
            "global_I": adata.uns["global_I"].astype(float),
        }
    )
    # Stable row order avoids any accidental ordering drift before AUROC.
    scored = scored.sort_values("pair_id", kind="mergesort").reset_index(drop=True)
    if scored["pair_id"].duplicated().any():
        dup_n = int(scored["pair_id"].duplicated().sum())
        raise RuntimeError(f"Duplicate pair_id detected after extraction: {dup_n}")

    ligand_df = adata.uns["ligand"]
    receptor_df = adata.uns["receptor"]
    positives = []
    strict_contains_both_flags = []
    strict_exact_flags = []
    ligand_members_txt = []
    receptor_members_txt = []
    target_receptors_set = set(target_receptors)
    for idx in scored["pair_id"].values:
        ligands = set(ligand_df.loc[idx].dropna().astype(str).tolist())
        receptors = set(receptor_df.loc[idx].dropna().astype(str).tolist())
        ligand_members_txt.append("|".join(sorted(ligands)))
        receptor_members_txt.append("|".join(sorted(receptors)))
        is_current = int((target_ligand in ligands) and (len(receptors & target_receptors_set) > 0))
        is_contains_both = int((target_ligand in ligands) and target_receptors_set.issubset(receptors))
        is_exact = int((target_ligand in ligands) and (receptors == target_receptors_set))
        positives.append(is_current)
        strict_contains_both_flags.append(is_contains_both)
        strict_exact_flags.append(is_exact)
    labels = np.asarray(positives, dtype=int)

    eps = 1e-300
    scores = -np.log10(np.clip(scored["perm_pval"].to_numpy(dtype=float), eps, 1.0))
    if labels.shape[0] != scores.shape[0]:
        raise RuntimeError(f"Label/score length mismatch: labels={labels.shape[0]}, scores={scores.shape[0]}")
    if not np.isin(labels, [0, 1]).all():
        raise RuntimeError("Labels are not binary {0,1}")
    if scored["pair_id"].isna().any():
        raise RuntimeError("Missing sample_id/pair_id detected in scored rows")

    n_pos = int(labels.sum())
    if n_pos == 0:
        raise RuntimeError(
            f"No positive pair found for target {target_ligand}-({','.join(target_receptors)}) "
            f"in SpatialDM candidates"
        )
    if n_pos == len(labels):
        raise RuntimeError("All candidate pairs labeled positive; AUROC undefined")

    # Detailed diagnostics to debug unexpectedly low AUROC.
    n_total = labels.shape[0]
    n_neg = n_total - n_pos
    label_unique = np.unique(labels)
    score_mean = float(np.mean(scores))
    score_std = float(np.std(scores))
    score_min = float(np.min(scores))
    score_max = float(np.max(scores))
    corr = float(np.corrcoef(labels, scores)[0, 1]) if score_std > 0 else float("nan")
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    pos_mean = float(np.mean(pos_scores)) if pos_scores.size else float("nan")
    neg_mean = float(np.mean(neg_scores)) if neg_scores.size else float("nan")
    pos_std = float(np.std(pos_scores)) if pos_scores.size else float("nan")
    neg_std = float(np.std(neg_scores)) if neg_scores.size else float("nan")
    overlap = float(np.mean(pos_scores <= np.median(neg_scores))) if pos_scores.size and neg_scores.size else float("nan")

    print(f"[DEBUG] y_true dtype/shape: {labels.dtype}/{labels.shape}")
    print(f"[DEBUG] y_score dtype/shape: {scores.dtype}/{scores.shape}")
    print(f"[DEBUG] labels unique values: {label_unique.tolist()}")
    print(f"[DEBUG] class counts: positives={n_pos}, negatives={n_neg}, positive_ratio={n_pos / n_total:.6f}")
    print(
        f"[DEBUG] score stats: min={score_min:.6g}, max={score_max:.6g}, "
        f"mean={score_mean:.6g}, std={score_std:.6g}"
    )
    print(f"[DEBUG] label-score correlation (Pearson): {corr:.6g}")
    print(
        f"[DEBUG] pos/neg score summary: pos_mean={pos_mean:.6g}, pos_std={pos_std:.6g}, "
        f"neg_mean={neg_mean:.6g}, neg_std={neg_std:.6g}, pos<=median(neg)={overlap:.6g}"
    )
    print("[DEBUG] first 10 label-score rows:")
    print(
        pd.DataFrame(
            {
                "sample_id": scored["pair_id"].astype(str).values[:10],
                "true_label": labels[:10],
                "pred_score": scores[:10],
            }
        ).to_string(index=False)
    )
    if score_std < 1e-10:
        print("[WARN] pred_score is nearly constant; AUROC will be uninformative.")
    if (n_pos / n_total) < 0.01:
        print("[WARN] Highly imbalanced labels (<1% positives); AUROC may appear low/unstable to signal quality.")
    if pos_scores.size:
        pos_i = scored.loc[labels == 1, "global_I"].to_numpy(dtype=float)
        neg_i = scored.loc[labels == 0, "global_I"].to_numpy(dtype=float)
        print(
            f"[DEBUG] global_I summary: pos_mean={float(np.mean(pos_i)):.6g}, neg_mean={float(np.mean(neg_i)):.6g}, "
            f"pos_median={float(np.median(pos_i)):.6g}, neg_median={float(np.median(neg_i)):.6g}"
        )

    print(
        f"[DEBUG] AUROC inputs: n={labels.shape[0]}, positives={n_pos}, negatives={labels.shape[0]-n_pos}, "
        f"score_min={float(np.min(scores)):.6g}, score_max={float(np.max(scores)):.6g}, "
        f"score_mean={float(np.mean(scores)):.6g}"
    )
    auroc = float(roc_auc_score(labels, scores))
    auroc_flipped = float(roc_auc_score(labels, -scores))
    print(f"[DEBUG] AUROC(normal)={auroc:.6g}, AUROC(flipped_score)={auroc_flipped:.6g}")
    if auroc < 0.5 and auroc_flipped > 0.5:
        print(
            "[WARN] AUROC improves when score sign is flipped. "
            "This suggests score direction may be opposite to expected signal direction."
        )

    scored["score_neglog10_perm_pval"] = scores
    scored["label_positive"] = labels
    scored["ligand_members"] = ligand_members_txt
    scored["receptor_members"] = receptor_members_txt
    scored["strict_contains_both"] = np.asarray(strict_contains_both_flags, dtype=int)
    scored["strict_exact_target_set"] = np.asarray(strict_exact_flags, dtype=int)
    scored["auroc_used"] = auroc
    scored["auroc_flipped"] = auroc_flipped
    return scored, auroc, n_pos


def run_spatialdm_scores_only(
    adata: ad.AnnData,
    n_perm: int,
    seed: int,
) -> pd.DataFrame:
    """
    Run SpatialDM and return pair-level scores only (no pair-truth label construction).
    Used by condition-level evaluation to avoid mixing proxy/exact pair labels.
    """
    set_global_seed(seed, "spatialdm_global")
    sdm.weight_matrix(adata, l=1.2, cutoff=0.2, single_cell=False)
    sdm.extract_lr(adata, "human", min_cell=0, datahost="package")
    sdm.spatialdm_global(adata, n_perm=n_perm, method="both", nproc=1)

    global_res = adata.uns["global_res"].copy()
    if "perm_pval" not in global_res.columns:
        raise RuntimeError("SpatialDM global output missing perm_pval; cannot compute condition-level score")

    scored = pd.DataFrame(
        {
            "pair_id": global_res.index.astype(str),
            "perm_pval": global_res["perm_pval"].astype(float).values,
            "global_I": adata.uns["global_I"].astype(float),
        }
    )
    scored = scored.sort_values("pair_id", kind="mergesort").reset_index(drop=True)
    if scored["pair_id"].duplicated().any():
        dup_n = int(scored["pair_id"].duplicated().sum())
        raise RuntimeError(f"Duplicate pair_id detected after extraction: {dup_n}")

    eps = 1e-300
    scored["score_neglog10_perm_pval"] = -np.log10(np.clip(scored["perm_pval"].to_numpy(dtype=float), eps, 1.0))

    ligand_df = adata.uns["ligand"]
    receptor_df = adata.uns["receptor"]
    ligand_members_txt = []
    receptor_members_txt = []
    for idx in scored["pair_id"].values:
        ligands = set(ligand_df.loc[idx].dropna().astype(str).tolist())
        receptors = set(receptor_df.loc[idx].dropna().astype(str).tolist())
        ligand_members_txt.append("|".join(sorted(ligands)))
        receptor_members_txt.append("|".join(sorted(receptors)))
    scored["ligand_members"] = ligand_members_txt
    scored["receptor_members"] = receptor_members_txt
    return scored


def compute_direction_diagnostics(scored: pd.DataFrame) -> Dict[str, float]:
    """
    Compute score-direction and label-alignment diagnostics from aligned scored rows.
    """
    y_true = scored["label_positive"].to_numpy(dtype=int)
    y_score = scored["score_neglog10_perm_pval"].to_numpy(dtype=float)
    n_total = int(y_true.shape[0])
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]

    auroc_normal = float(roc_auc_score(y_true, y_score))
    auroc_flipped = float(roc_auc_score(y_true, -y_score))

    # Rank diagnostics: where positives land in the score ordering.
    order_desc = np.argsort(-y_score)
    rank_desc = np.empty_like(order_desc)
    rank_desc[order_desc] = np.arange(n_total)
    pos_rank_pct = (rank_desc[y_true == 1] + 1) / n_total if n_pos > 0 else np.array([])

    pos_global_i = scored.loc[y_true == 1, "global_I"].to_numpy(dtype=float) if "global_I" in scored.columns else np.array([])
    neg_global_i = scored.loc[y_true == 0, "global_I"].to_numpy(dtype=float) if "global_I" in scored.columns else np.array([])

    score_direction_warning = bool((auroc_normal < 0.5) and (auroc_flipped > 0.5))
    label_definition_warning = bool(
        (n_pos <= 5) or (np.mean(pos) < np.mean(neg)) or (np.median(pos_rank_pct) > 0.5 if pos_rank_pct.size else False)
    )
    return {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "auroc_normal": auroc_normal,
        "auroc_flipped": auroc_flipped,
        "auroc_one_minus_score": auroc_flipped,  # affine-equivalent to using -score
        "pos_mean": float(np.mean(pos)) if pos.size else float("nan"),
        "neg_mean": float(np.mean(neg)) if neg.size else float("nan"),
        "pos_median": float(np.median(pos)) if pos.size else float("nan"),
        "neg_median": float(np.median(neg)) if neg.size else float("nan"),
        "pos_q25": float(np.quantile(pos, 0.25)) if pos.size else float("nan"),
        "pos_q75": float(np.quantile(pos, 0.75)) if pos.size else float("nan"),
        "neg_q25": float(np.quantile(neg, 0.25)) if neg.size else float("nan"),
        "neg_q75": float(np.quantile(neg, 0.75)) if neg.size else float("nan"),
        "pos_rank_pct_median_desc": float(np.median(pos_rank_pct)) if pos_rank_pct.size else float("nan"),
        "pos_rank_pct_min_desc": float(np.min(pos_rank_pct)) if pos_rank_pct.size else float("nan"),
        "pos_rank_pct_max_desc": float(np.max(pos_rank_pct)) if pos_rank_pct.size else float("nan"),
        "pos_global_I_mean": float(np.mean(pos_global_i)) if pos_global_i.size else float("nan"),
        "neg_global_I_mean": float(np.mean(neg_global_i)) if neg_global_i.size else float("nan"),
        "score_direction_warning": int(score_direction_warning),
        "label_definition_warning": int(label_definition_warning),
    }


def extract_effective_size_from_log(log_path: Path) -> str:
    text = log_path.read_text(encoding="utf-8")
    m = re.search(r"using ([0-9.eE+-]+) instead", text)
    return m.group(1) if m else "as_is"


def export_prediction_csv(
    scored: pd.DataFrame,
    out_csv: Path,
    pair_index: int,
    bootstrap_idx: int,
    interaction_size: float,
) -> pd.DataFrame:
    """
    Export sample-level prediction rows used for AUROC:
      - true_label <- label_positive
      - pred_score <- score_neglog10_perm_pval
    """
    if "label_positive" not in scored.columns or "score_neglog10_perm_pval" not in scored.columns:
        raise RuntimeError(
            "Missing required columns for prediction export: label_positive and score_neglog10_perm_pval"
        )

    y_true = scored["label_positive"].to_numpy()
    y_score = scored["score_neglog10_perm_pval"].to_numpy()
    if y_true.shape[0] != y_score.shape[0]:
        raise RuntimeError(
            f"Label/score length mismatch before export: labels={y_true.shape[0]}, scores={y_score.shape[0]}"
        )

    if "pair_id" in scored.columns:
        sample_id = scored["pair_id"].astype(str).values
    else:
        sample_id = np.arange(scored.shape[0]).astype(str)

    pred_df = pd.DataFrame(
        {
            "sample_id": sample_id,
            "true_label": y_true,
            "pred_score": y_score,
            "pair_index": int(pair_index),
            "bootstrap_idx": int(bootstrap_idx),
            "interaction_size": float(interaction_size),
        }
    )

    print(f"[DEBUG] prediction labels len: {len(y_true)}")
    print(f"[DEBUG] prediction scores len: {len(y_score)}")
    print(
        f"[DEBUG] prediction score summary: min={float(np.min(y_score)):.6g}, "
        f"max={float(np.max(y_score)):.6g}, mean={float(np.mean(y_score)):.6g}"
    )
    print(
        f"[DEBUG] prediction label counts: positives={int(np.sum(y_true==1))}, "
        f"negatives={int(np.sum(y_true==0))}"
    )
    print("[DEBUG] prediction first 5 rows:")
    print(pred_df.head(5).to_string(index=False))

    pred_df.to_csv(out_csv, index=False)
    print(f"[INFO] Saved prediction.csv: {out_csv}")
    return pred_df


def write_debug_input_shapes(
    out_path: Path,
    source_dir: Path,
    work_dir: Path,
    pair_index: int,
    bootstrap_idx: int,
    seed: int,
    interaction_sizes: List[float],
) -> Dict[str, str]:
    """
    Save key input diagnostics to a text file for reproducibility checks.
    """
    x_src, genes_src = load_expression(source_dir)
    pos_src = load_positions(source_dir)
    x_work, genes_work = load_expression(work_dir)
    pos_work = load_positions(work_dir)

    lines = [
        f"pair_index={pair_index}",
        f"bootstrap_idx={bootstrap_idx}",
        f"seed={seed}",
        f"interaction_sizes={interaction_sizes}",
        f"source_expr_shape={x_src.shape}",
        f"source_pos_shape={pos_src.shape}",
        f"work_expr_shape={x_work.shape}",
        f"work_pos_shape={pos_work.shape}",
        f"source_expr_md5={array_md5(x_src)}",
        f"work_expr_md5={array_md5(x_work)}",
        f"source_pos_md5={array_md5(pos_src)}",
        f"work_pos_md5={array_md5(pos_work)}",
        f"source_first_genes={genes_src[:8]}",
        f"work_first_genes={genes_work[:8]}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] Saved debug input snapshot: {out_path}")
    return {
        "source_expr_md5": array_md5(x_src),
        "work_expr_md5": array_md5(x_work),
        "source_pos_md5": array_md5(pos_src),
        "work_pos_md5": array_md5(pos_work),
    }


def select_condition_subset(
    cond_df: pd.DataFrame,
    target_ligand: str,
    mode: str,
    topk: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select a fixed candidate-pair subset for condition-level AUROC.
    The selected sample_id set is held fixed across all interaction sizes.
    """
    req_cols = {"sample_id", "interaction_size", "pred_score", "ligand_members"}
    missing = req_cols - set(cond_df.columns)
    if missing:
        raise RuntimeError(f"condition subset selection missing columns: {sorted(missing)}")

    meta = cond_df.sort_values(["sample_id", "interaction_size"], kind="mergesort").drop_duplicates("sample_id")
    if mode == "all":
        selected_ids = meta["sample_id"].astype(str).tolist()
    elif mode == "target_ligand":
        mask = meta["ligand_members"].astype(str).str.split("|").apply(lambda xs: target_ligand in set(xs))
        selected_ids = meta.loc[mask, "sample_id"].astype(str).tolist()
    elif mode in {"topk_baseline", "target_ligand_topk_baseline"}:
        base_size = float(np.min(cond_df["interaction_size"].to_numpy(dtype=float)))
        base = cond_df.loc[cond_df["interaction_size"] == base_size, ["sample_id", "pred_score", "ligand_members"]].copy()
        base = base.sort_values("sample_id", kind="mergesort").drop_duplicates("sample_id")
        if mode == "target_ligand_topk_baseline":
            mask = base["ligand_members"].astype(str).str.split("|").apply(lambda xs: target_ligand in set(xs))
            base = base.loc[mask].copy()
        base = base.sort_values("pred_score", ascending=False, kind="mergesort")
        selected_ids = base["sample_id"].astype(str).head(int(topk)).tolist()
    else:
        raise RuntimeError(f"Unsupported condition_subset_mode: {mode}")

    selected_ids = sorted(set(selected_ids))
    if not selected_ids:
        raise RuntimeError(f"No sample_id selected for condition subset mode={mode}")

    # Keep only sample_ids present in every interaction size to enforce fixed comparisons.
    sizes = sorted(cond_df["interaction_size"].astype(float).unique().tolist())
    id_sets = []
    for s in sizes:
        ids_s = set(cond_df.loc[cond_df["interaction_size"] == s, "sample_id"].astype(str).tolist())
        id_sets.append(ids_s)
    common_ids = sorted(set(selected_ids).intersection(*id_sets))
    if not common_ids:
        raise RuntimeError("Condition subset intersection across interaction sizes is empty")

    subset_df = cond_df[cond_df["sample_id"].astype(str).isin(common_ids)].copy()
    subset_df = subset_df.sort_values(["interaction_size", "sample_id"], kind="mergesort").reset_index(drop=True)
    subset_meta = pd.DataFrame({"sample_id": common_ids})
    return subset_df, subset_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="AUROC validation for SpatialDM simulation")
    parser.add_argument("--data_dir", default="./", help="Directory containing simulation_code.py and data files")
    parser.add_argument("--output_dir", default="./auroc_validation_output", help="Directory to save outputs")
    parser.add_argument("--pair_index", type=int, default=0, help="Pair index for simulation")
    parser.add_argument("--bootstrap_idx", type=int, default=0, help="Bootstrap index for simulation")
    parser.add_argument("--n_perm", type=int, default=200, help="Permutation count for SpatialDM global detection")
    parser.add_argument("--seed", type=int, default=20260315, help="Global seed for deterministic debugging")
    parser.add_argument(
        "--eval_mode",
        choices=["condition", "pair"],
        default="condition",
        help="Primary evaluation mode. 'condition' treats interaction>0 as positive vs 0 as negative.",
    )
    parser.add_argument(
        "--condition_subset_mode",
        choices=["all", "target_ligand", "topk_baseline", "target_ligand_topk_baseline"],
        default="all",
        help="Fixed candidate subset for condition-level AUROC.",
    )
    parser.add_argument(
        "--condition_subset_topk",
        type=int,
        default=200,
        help="Top-k used by condition subset modes that include topk_baseline.",
    )
    parser.add_argument(
        "--interaction_sizes",
        nargs="+",
        type=float,
        default=[0.0, 0.99],
        help="Interaction sizes to test",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed, "main")

    # Static side-effect check: SpatialDM stats come from spatialdm package files, not svca modules.
    print(f"[INFO] spatialdm module: {sdm.__file__}")
    print(f"[INFO] Using score: -log10(perm_pval) from adata.uns['global_res']['perm_pval']")

    pair_db_path = data_dir / "ligand_recptor_pairs_sim.csv"
    pair_db = pd.read_csv(pair_db_path, index_col=0)
    _debug_df("pair_db", pair_db_path, pair_db)
    target_pair = pair_db.index[args.pair_index]
    target_ligand = str(pair_db.loc[target_pair, "L"])
    target_receptors = []
    for col in ["R1", "R2"]:
        if col in pair_db.columns:
            val = str(pair_db.loc[target_pair, col])
            if val != "nan" and val.strip() != "":
                target_receptors.append(val)
    if not target_receptors:
        raise RuntimeError(f"No receptor found for pair_index={args.pair_index}")

    # Used only for the expression matrix presence check.
    target_receptor = target_receptors[0]
    print(
        f"[INFO] Target pair_index={args.pair_index}, bootstrap_idx={args.bootstrap_idx}, "
        f"target_ligand={target_ligand}, target_receptors={target_receptors}"
    )
    print(
        f"[INFO] Condition subset mode={args.condition_subset_mode}, "
        f"topk={args.condition_subset_topk}"
    )

    work_data_dir = prepare_work_data_dir(data_dir, output_dir / "work_data", target_ligand, target_receptor)
    input_hashes = write_debug_input_shapes(
        out_path=output_dir / "debug_input_shapes.txt",
        source_dir=data_dir,
        work_dir=work_data_dir,
        pair_index=args.pair_index,
        bootstrap_idx=args.bootstrap_idx,
        seed=args.seed,
        interaction_sizes=[float(s) for s in args.interaction_sizes],
    )

    summary_rows = []
    sim_arrays = {}
    all_predictions = []
    condition_rows = []
    paper_rows = []
    label_truth_snapshot = None

    for i, size in enumerate(args.interaction_sizes):
        run_seed = int(args.seed + i * 1000)
        run_dir = output_dir / f"interaction_{size}"
        print(f"[INFO] Running simulation for interaction_size={size} with seed={run_seed}")
        sim = run_simulation(work_data_dir, run_dir, args.pair_index, args.bootstrap_idx, size, run_seed)
        sim_arrays[size] = sim
        print(f"[INFO] Running SpatialDM detection for interaction_size={size} with seed={run_seed}")
        adata = make_adata_with_simulated_ligand(work_data_dir, sim, target_ligand)
        if args.eval_mode == "condition":
            scored = run_spatialdm_scores_only(adata, args.n_perm, run_seed)
            auroc = float("nan")
            n_pos = -1
        else:
            scored, auroc, n_pos = run_spatialdm_and_scores(adata, args.n_perm, target_ligand, target_receptors, run_seed)
        scored.to_csv(run_dir / "pair_scores.csv", index=False)
        if args.eval_mode == "pair":
            pred_df = export_prediction_csv(
                scored=scored,
                out_csv=run_dir / "prediction.csv",
                pair_index=args.pair_index,
                bootstrap_idx=args.bootstrap_idx,
                interaction_size=size,
            )
            if not pred_df["sample_id"].astype(str).equals(scored["pair_id"].astype(str)):
                raise RuntimeError("sample_id alignment check failed between scored and prediction export")
            debug_df = pred_df.copy()
            debug_df["perm_pval"] = scored["perm_pval"].to_numpy()
            debug_df["global_I"] = scored["global_I"].to_numpy()
            debug_df["strict_contains_both"] = scored["strict_contains_both"].to_numpy(dtype=int)
            debug_df["strict_exact_target_set"] = scored["strict_exact_target_set"].to_numpy(dtype=int)
            debug_df["ligand_members"] = scored["ligand_members"].astype(str).to_numpy()
            debug_df["receptor_members"] = scored["receptor_members"].astype(str).to_numpy()
            debug_df["auroc_normal"] = float(roc_auc_score(debug_df["true_label"], debug_df["pred_score"]))
            debug_df["auroc_flipped"] = float(roc_auc_score(debug_df["true_label"], -debug_df["pred_score"]))
            debug_df.to_csv(run_dir / "debug_labels_scores.csv", index=False)
            debug_df.to_csv(output_dir / f"debug_labels_scores_interaction_{size}.csv", index=False)
            all_predictions.append(pred_df)
            condition_rows.append(debug_df.copy())
        else:
            cond_pred = pd.DataFrame(
                {
                    "sample_id": scored["pair_id"].astype(str).values,
                    "pair_index": int(args.pair_index),
                    "bootstrap_idx": int(args.bootstrap_idx),
                    "interaction_size": float(size),
                    "pred_score": scored["score_neglog10_perm_pval"].to_numpy(dtype=float),
                    "perm_pval": scored["perm_pval"].to_numpy(dtype=float),
                    "global_I": scored["global_I"].to_numpy(dtype=float),
                    "ligand_members": scored["ligand_members"].astype(str).values,
                    "receptor_members": scored["receptor_members"].astype(str).values,
                }
            )
            cond_pred.to_csv(run_dir / "prediction.csv", index=False)
            condition_rows.append(cond_pred.copy())
        # Paper-style prediction table: per interaction dataset, all candidate pairs.
        # true_label_paper uses strict exact simulation truth.
        direction_diag = {}
        if args.eval_mode == "pair":
            paper_pred = pd.DataFrame(
                {
                    "sample_id": scored["pair_id"].astype(str).values,
                    "pair_index": int(args.pair_index),
                    "bootstrap_idx": int(args.bootstrap_idx),
                    "interaction_size": float(size),
                    "true_label_paper": scored["strict_exact_target_set"].to_numpy(dtype=int),
                    "true_label_contains_both": scored["strict_contains_both"].to_numpy(dtype=int),
                    "true_label_overlap_proxy": scored["label_positive"].to_numpy(dtype=int),
                    "pred_score": scored["score_neglog10_perm_pval"].to_numpy(dtype=float),
                    "global_I": scored["global_I"].to_numpy(dtype=float),
                    "perm_pval": scored["perm_pval"].to_numpy(dtype=float),
                    "ligand_members": scored["ligand_members"].astype(str).values,
                    "receptor_members": scored["receptor_members"].astype(str).values,
                }
            )
            paper_pred.to_csv(output_dir / f"paper_style_prediction_{size}.csv", index=False)

            # Keep one snapshot of label definitions vs simulation-truth variants.
            if label_truth_snapshot is None:
                label_truth_snapshot = paper_pred[
                    [
                        "sample_id",
                        "true_label_paper",
                        "true_label_contains_both",
                        "true_label_overlap_proxy",
                        "ligand_members",
                        "receptor_members",
                    ]
                ].copy()

            direction_diag = compute_direction_diagnostics(scored)
            print(
                f"[DEBUG] direction diag interaction={size}: "
                f"auroc_normal={direction_diag['auroc_normal']:.6g}, "
                f"auroc_flipped={direction_diag['auroc_flipped']:.6g}, "
                f"pos_mean={direction_diag['pos_mean']:.6g}, neg_mean={direction_diag['neg_mean']:.6g}, "
                f"score_direction_warning={direction_diag['score_direction_warning']}, "
                f"label_definition_warning={direction_diag['label_definition_warning']}"
            )

        summary_rows.append(
            {
                "interaction_size": size,
                "effective_size": extract_effective_size_from_log(run_dir / "simulation.log"),
                "auroc": auroc,
                "n_pairs": int(scored.shape[0]),
                "n_positive": n_pos,
                "score_min": float(scored["score_neglog10_perm_pval"].min()),
                "score_max": float(scored["score_neglog10_perm_pval"].max()),
                "seed": run_seed,
                "sim_md5": array_md5(sim),
                "source_expr_md5": input_hashes["source_expr_md5"],
                "work_expr_md5": input_hashes["work_expr_md5"],
                **direction_diag,
            }
        )
        if args.eval_mode == "pair":
            # Paper-style AUROC comparison for label-definition variants.
            paper_y = scored["strict_exact_target_set"].to_numpy(dtype=int)
            contains_y = scored["strict_contains_both"].to_numpy(dtype=int)
            overlap_y = scored["label_positive"].to_numpy(dtype=int)
            paper_score = scored["score_neglog10_perm_pval"].to_numpy(dtype=float)

            def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
                return float(roc_auc_score(y, s)) if np.unique(y).size == 2 else float("nan")

            paper_rows.append(
                {
                    "interaction_size": float(size),
                    "pair_index": int(args.pair_index),
                    "bootstrap_idx": int(args.bootstrap_idx),
                    "n_pairs": int(scored.shape[0]),
                    "n_pos_paper_exact": int(np.sum(paper_y)),
                    "n_pos_contains_both": int(np.sum(contains_y)),
                    "n_pos_overlap_proxy": int(np.sum(overlap_y)),
                    "auroc_paper_exact": _safe_auc(paper_y, paper_score),
                    "auroc_contains_both": _safe_auc(contains_y, paper_score),
                    "auroc_overlap_proxy": _safe_auc(overlap_y, paper_score),
                }
            )
            print(f"[INFO] AUROC={auroc:.4f} (pairs={scored.shape[0]}, positives={n_pos})")

    # Check simulated phenotype changes across interaction sizes (non-identical arrays).
    sizes = list(args.interaction_sizes)
    base = sim_arrays[sizes[0]]
    diff_rows = []
    for s in sizes[1:]:
        l2 = float(np.linalg.norm(sim_arrays[s] - base))
        identical = bool(np.array_equal(sim_arrays[s], base))
        diff_rows.append({"size_vs_base": f"{s} vs {sizes[0]}", "l2_diff": l2, "identical": identical})
    pd.DataFrame(diff_rows).to_csv(output_dir / "simulation_difference_checks.csv", index=False)

    summary = pd.DataFrame(summary_rows).sort_values("interaction_size")
    summary.to_csv(output_dir / "pair_level_auroc_summary.csv", index=False)
    summary.to_csv(output_dir / "debug_pair_bootstrap_summary.csv", index=False)
    summary.to_csv(output_dir / "direction_debug_summary.csv", index=False)
    if paper_rows:
        paper_summary = pd.DataFrame(paper_rows).sort_values("interaction_size")
        paper_summary.to_csv(output_dir / "paper_style_auroc_summary.csv", index=False)
        print(f"[INFO] Saved paper-style AUROC summary: {output_dir / 'paper_style_auroc_summary.csv'}")
    if label_truth_snapshot is not None:
        label_truth_snapshot.to_csv(output_dir / "label_definition_vs_sim_truth.csv", index=False)
        print(f"[INFO] Saved label definition mapping: {output_dir / 'label_definition_vs_sim_truth.csv'}")
    if all_predictions:
        combined_pred = pd.concat(all_predictions, ignore_index=True)
        combined_pred.to_csv(output_dir / "prediction.csv", index=False)
        print(f"[INFO] Saved combined prediction.csv: {output_dir / 'prediction.csv'}")

    # Condition-discrimination evaluation (goal B):
    # positive control = interaction_size > 0, negative control = interaction_size == 0
    if condition_rows:
        cond_df_full = pd.concat(condition_rows, ignore_index=True)
        cond_df_full["true_label_condition"] = (cond_df_full["interaction_size"] > 0.0).astype(int)
        cond_df_full.to_csv(output_dir / "condition_discrimination_samples_full.csv", index=False)

        cond_df, subset_meta = select_condition_subset(
            cond_df=cond_df_full,
            target_ligand=target_ligand,
            mode=args.condition_subset_mode,
            topk=args.condition_subset_topk,
        )
        cond_df.to_csv(output_dir / "condition_discrimination_samples.csv", index=False)
        subset_meta.to_csv(output_dir / "condition_subset_selected_ids.csv", index=False)
        subset_summary = pd.DataFrame(
            [
                {
                    "subset_mode": args.condition_subset_mode,
                    "subset_topk": int(args.condition_subset_topk),
                    "n_rows_full": int(cond_df_full.shape[0]),
                    "n_rows_subset": int(cond_df.shape[0]),
                    "n_sample_ids_full": int(cond_df_full["sample_id"].astype(str).nunique()),
                    "n_sample_ids_subset": int(cond_df["sample_id"].astype(str).nunique()),
                    "target_ligand": target_ligand,
                }
            ]
        )
        subset_summary.to_csv(output_dir / "condition_subset_summary.csv", index=False)
        print(f"[INFO] Saved condition discrimination samples (subset): {output_dir / 'condition_discrimination_samples.csv'}")

        has_zero = bool((cond_df["interaction_size"] == 0.0).any())
        has_pos = bool((cond_df["interaction_size"] > 0.0).any())
        cond_metrics: Dict[str, float] = {}
        if has_zero and has_pos:
            auroc_cond_0_vs_pos = float(roc_auc_score(cond_df["true_label_condition"], cond_df["pred_score"]))
            cond_metrics["auroc_0_vs_gt0"] = auroc_cond_0_vs_pos
        else:
            cond_metrics["auroc_0_vs_gt0"] = float("nan")

        max_size = float(np.max(cond_df["interaction_size"].values))
        subset_hi = cond_df[cond_df["interaction_size"].isin([0.0, max_size])].copy()
        if subset_hi["true_label_condition"].nunique() == 2:
            auroc_cond_0_vs_hi = float(roc_auc_score(subset_hi["true_label_condition"], subset_hi["pred_score"]))
            cond_metrics["auroc_0_vs_max"] = auroc_cond_0_vs_hi
        else:
            cond_metrics["auroc_0_vs_max"] = float("nan")
        # Condition-level score-direction diagnostics (no pair-truth labels).
        score_defs = {
            "pred_score_neglog10_perm": cond_df["pred_score"].to_numpy(dtype=float),
            "pred_score_neglog10_perm_flipped": -cond_df["pred_score"].to_numpy(dtype=float),
            "global_I": cond_df["global_I"].to_numpy(dtype=float),
            "global_I_flipped": -cond_df["global_I"].to_numpy(dtype=float),
            "perm_pval_raw": cond_df["perm_pval"].to_numpy(dtype=float),
            "one_minus_perm_pval": 1.0 - cond_df["perm_pval"].to_numpy(dtype=float),
        }
        y_cond_all = cond_df["true_label_condition"].to_numpy(dtype=int)
        y_cond_hi = subset_hi["true_label_condition"].to_numpy(dtype=int)
        direction_rows = []
        for name, s_all in score_defs.items():
            if name == "pred_score_neglog10_perm":
                s_hi = subset_hi["pred_score"].to_numpy(dtype=float)
            elif name == "pred_score_neglog10_perm_flipped":
                s_hi = -subset_hi["pred_score"].to_numpy(dtype=float)
            elif name == "global_I":
                s_hi = subset_hi["global_I"].to_numpy(dtype=float)
            elif name == "global_I_flipped":
                s_hi = -subset_hi["global_I"].to_numpy(dtype=float)
            elif name == "perm_pval_raw":
                s_hi = subset_hi["perm_pval"].to_numpy(dtype=float)
            elif name == "one_minus_perm_pval":
                s_hi = 1.0 - subset_hi["perm_pval"].to_numpy(dtype=float)
            else:
                raise RuntimeError(f"Unhandled score definition: {name}")
            auc_all = float(roc_auc_score(y_cond_all, s_all)) if np.unique(y_cond_all).size == 2 else float("nan")
            auc_hi = float(roc_auc_score(y_cond_hi, s_hi)) if np.unique(y_cond_hi).size == 2 else float("nan")
            direction_rows.append(
                {
                    "score_name": name,
                    "auroc_0_vs_gt0": auc_all,
                    "auroc_0_vs_max": auc_hi,
                    "score_mean": float(np.mean(s_all)),
                    "score_std": float(np.std(s_all)),
                    "score_min": float(np.min(s_all)),
                    "score_max": float(np.max(s_all)),
                }
            )
        direction_df = pd.DataFrame(direction_rows).sort_values("auroc_0_vs_max", ascending=False)
        direction_df.to_csv(output_dir / "condition_score_direction_summary.csv", index=False)

        # Interaction-wise score behavior for condition-level interpretation.
        score_by_size = (
            cond_df.groupby("interaction_size", as_index=False)
            .agg(
                n=("pred_score", "size"),
                pred_score_mean=("pred_score", "mean"),
                pred_score_median=("pred_score", "median"),
                pred_score_std=("pred_score", "std"),
                global_I_mean=("global_I", "mean"),
                global_I_median=("global_I", "median"),
                perm_pval_mean=("perm_pval", "mean"),
                perm_pval_median=("perm_pval", "median"),
            )
            .sort_values("interaction_size")
        )
        score_by_size.to_csv(output_dir / "condition_score_by_interaction.csv", index=False)
        pred_mono = bool(score_by_size["pred_score_mean"].is_monotonic_increasing)
        global_i_mono = bool(score_by_size["global_I_mean"].is_monotonic_increasing)

        cond_summary = pd.DataFrame(
            [
                {
                    "pair_index": args.pair_index,
                    "bootstrap_idx": args.bootstrap_idx,
                    "n_rows": int(cond_df.shape[0]),
                    "n_rows_full": int(cond_df_full.shape[0]),
                    "condition_subset_mode": str(args.condition_subset_mode),
                    "condition_subset_topk": int(args.condition_subset_topk),
                    "n_neg_interaction0": int((cond_df["true_label_condition"] == 0).sum()),
                    "n_pos_interaction_gt0": int((cond_df["true_label_condition"] == 1).sum()),
                    "auroc_0_vs_gt0": cond_metrics["auroc_0_vs_gt0"],
                    "auroc_0_vs_max": cond_metrics["auroc_0_vs_max"],
                    "auroc_0_vs_gt0_flipped": float(roc_auc_score(y_cond_all, -cond_df["pred_score"].to_numpy(dtype=float)))
                    if np.unique(y_cond_all).size == 2
                    else float("nan"),
                    "auroc_0_vs_max_flipped": float(roc_auc_score(y_cond_hi, -subset_hi["pred_score"].to_numpy(dtype=float)))
                    if np.unique(y_cond_hi).size == 2
                    else float("nan"),
                    "max_interaction_size": max_size,
                    "pred_score_mean_monotonic_non_decreasing": int(pred_mono),
                    "global_I_mean_monotonic_non_decreasing": int(global_i_mono),
                    "best_condition_score_name": str(direction_df.iloc[0]["score_name"]),
                    "best_condition_auroc_0_vs_max": float(direction_df.iloc[0]["auroc_0_vs_max"]),
                }
            ]
        )
        cond_summary.to_csv(output_dir / "condition_discrimination_summary.csv", index=False)
        if args.eval_mode == "condition":
            # Keep default output name aligned with condition-level objective.
            cond_summary.to_csv(output_dir / "auroc_summary.csv", index=False)
        print(
            f"[RESULT] Condition AUROC (0 vs >0): {cond_metrics['auroc_0_vs_gt0']:.6g} | "
            f"(0 vs {max_size}): {cond_metrics['auroc_0_vs_max']:.6g}"
        )
        print(f"[RESULT] Best condition score for 0 vs {max_size}: {direction_df.iloc[0]['score_name']} "
              f"(AUROC={float(direction_df.iloc[0]['auroc_0_vs_max']):.6g})")

    if args.eval_mode == "pair":
        # Backward-compatible pair-level plotting.
        summary.to_csv(output_dir / "auroc_summary.csv", index=False)
        plt.figure(figsize=(6.5, 4.5))
        plt.plot(summary["interaction_size"], summary["auroc"], marker="o")
        plt.xlabel("interaction_size")
        plt.ylabel("AUROC")
        plt.title("SpatialDM AUROC vs Interaction Size")
        plt.ylim(0.0, 1.0)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "auroc_vs_interaction_size.png", dpi=180)
        plt.close()
        print("\n[RESULT] Pair-level AUROC summary")
        print(summary[["interaction_size", "auroc"]].to_string(index=False))
    else:
        print("\n[RESULT] Condition-level AUROC summary written to auroc_summary.csv")
    # Concise end-of-run diagnosis.
    if args.eval_mode == "pair" and ("score_direction_warning" in summary.columns):
        if int(summary["score_direction_warning"].sum()) == summary.shape[0]:
            diagnosis = "likely score-direction issue OR label semantics mismatch (flipped score consistently better)"
        elif int(summary["label_definition_warning"].sum()) == summary.shape[0]:
            diagnosis = "likely label-definition issue (positives sparse/low-ranked)"
        else:
            diagnosis = "mixed: likely both score-direction semantics and weak/ambiguous labeling"
    else:
        diagnosis = "condition-mode: see condition_score_direction_summary.csv for score-direction diagnosis"
    print(f"[RESULT] Direction/label diagnosis: {diagnosis}")
    print(f"\n[INFO] Saved to: {output_dir}")
    print("[INFO] Simulation difference checks saved to simulation_difference_checks.csv")


if __name__ == "__main__":
    main()
