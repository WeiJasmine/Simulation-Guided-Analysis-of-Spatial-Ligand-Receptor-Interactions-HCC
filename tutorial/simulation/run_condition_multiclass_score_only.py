#!/usr/bin/env python3
"""
Score-only multiclass condition classifier.

This script extends the score-only binary AUROC workflow to a rough 3-class setup:
- class 0: baseline interaction (default = min(interaction_sizes), e.g. 1e-6)
- class 1: intermediate interaction (all levels between baseline and max)
- class 2: max interaction (default = max(interaction_sizes), e.g. 0.99)

Pipeline:
1) load precomputed simulated ligand vectors (*_sim.npy),
2) run SpatialDM scoring in current environment,
3) build a multiclass feature table from score outputs,
4) run grouped cross-validation logistic classification (grouped by pair_index),
5) save predictions/metrics/summary tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

def parse_pair_indices(spec: str) -> List[int]:
    """Parse pair index spec like '0-24' or '0,1,2,7'."""
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        lo, hi = int(a), int(b)
        if lo > hi:
            lo, hi = hi, lo
        return list(range(lo, hi + 1))
    return sorted({int(x.strip()) for x in spec.split(",") if x.strip() != ""})


def parse_interaction_from_dirname(name: str) -> float:
    # expected style: interaction_0.99
    if not name.startswith("interaction_"):
        raise ValueError(f"Invalid interaction dir name: {name}")
    return float(name.replace("interaction_", "", 1))


def find_sim_file(sim_root: Path, pair_index: int, interaction_size: float, bootstrap_idx: int) -> Path:
    """
    Find simulation file by convention:
    <sim_root>/pair_<pair_index>/interaction_<size>/<bootstrap_idx>_sim.npy
    Fallback: single *_sim.npy in interaction dir.
    """
    pair_dir = sim_root / f"pair_{pair_index}"
    if not pair_dir.exists():
        raise FileNotFoundError(f"Pair dir not found: {pair_dir}")

    inter_dirs: List[Path] = []
    for d in pair_dir.glob("interaction_*"):
        if not d.is_dir():
            continue
        try:
            v = parse_interaction_from_dirname(d.name)
        except Exception:
            continue
        if abs(v - interaction_size) < 1e-12:
            inter_dirs.append(d)

    if not inter_dirs:
        found = [p.name for p in pair_dir.glob("interaction_*")]
        raise FileNotFoundError(
            f"No interaction dir for size={interaction_size} under {pair_dir}. Found={found}"
        )
    if len(inter_dirs) > 1:
        raise RuntimeError(f"Multiple dirs match interaction={interaction_size}: {inter_dirs}")
    inter_dir = inter_dirs[0]

    direct = inter_dir / f"{bootstrap_idx}_sim.npy"
    if direct.exists():
        return direct

    cands = sorted(p for p in inter_dir.glob("*_sim.npy") if not p.name.startswith("._"))
    if len(cands) == 1:
        return cands[0]
    if len(cands) == 0:
        raise FileNotFoundError(f"No *_sim.npy found in {inter_dir}")
    raise RuntimeError(
        f"Ambiguous *_sim.npy in {inter_dir}; missing bootstrap-specific file {direct}. "
        f"Candidates={[p.name for p in cands]}"
    )


def assign_ternary_label(values: pd.Series, baseline_interaction: float, max_interaction: float) -> np.ndarray:
    """
    Map interaction_size -> class id:
    0 = baseline, 1 = intermediate, 2 = max.
    """
    v = values.to_numpy(dtype=float)
    y = np.full(v.shape[0], 1, dtype=int)  # default intermediate
    y[np.isclose(v, baseline_interaction)] = 0
    y[np.isclose(v, max_interaction)] = 2
    return y


def select_subset_per_pair(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    Keep comparable sample_ids across all interaction levels within each pair.
    """
    kept = []
    for pair_idx, g in df.groupby("pair_index", sort=True):
        if mode == "all":
            selected_ids = set(g["sample_id"].astype(str))
        elif mode == "target_ligand":
            target_ligand = str(g["target_ligand"].iloc[0])
            selected_ids = set(
                g.loc[
                    g["ligand_members"].astype(str).str.split("|").apply(
                        lambda xs: target_ligand in set(xs)
                    ),
                    "sample_id",
                ].astype(str)
            )
        else:
            raise ValueError(f"Unsupported subset_mode={mode}")

        if not selected_ids:
            continue

        levels = sorted(g["interaction_size"].astype(float).unique().tolist())
        common = selected_ids.copy()
        for s in levels:
            ids_s = set(g.loc[np.isclose(g["interaction_size"], s), "sample_id"].astype(str).tolist())
            common &= ids_s
        if not common:
            continue

        gg = g[g["sample_id"].astype(str).isin(common)].copy()
        kept.append(gg)

    if not kept:
        raise RuntimeError(f"No rows remain after subset selection mode={mode}")

    out = pd.concat(kept, ignore_index=True)
    out = out.sort_values(["pair_index", "interaction_size", "sample_id"], kind="mergesort").reset_index(drop=True)
    return out


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-6
    p = np.clip(df["perm_pval"].to_numpy(dtype=float), eps, 1.0 - eps)
    feat = pd.DataFrame(
        {
            "pred_score": df["pred_score"].to_numpy(dtype=float),
            "pred_score_abs": np.abs(df["pred_score"].to_numpy(dtype=float)),
            "global_I": df["global_I"].to_numpy(dtype=float),
            "global_I_abs": np.abs(df["global_I"].to_numpy(dtype=float)),
            "perm_pval": p,
            "perm_pval_logit": np.log((1.0 - p) / p),
        }
    )
    return feat


def safe_macro_ovr_auc(y_true: np.ndarray, proba: np.ndarray, classes: List[int]) -> float:
    # Need >=2 classes in test fold for AUC to be defined.
    if np.unique(y_true).size < 2:
        return float("nan")
    y_bin = label_binarize(y_true, classes=classes)
    # If a class is absent in y_true, roc_auc_score may fail. Handle softly.
    try:
        return float(roc_auc_score(y_bin, proba, average="macro", multi_class="ovr"))
    except Exception:
        return float("nan")


def compute_training_sample_weights(
    y_train: np.ndarray,
    group_train: np.ndarray,
    mode: str,
    class_weight_power: float = 1.0,
    pair_weight_power: float = 1.0,
) -> np.ndarray:
    """
    Build training sample weights for fold-level fitting.

    Modes:
    - none: all ones
    - class_balanced: inverse-frequency class weighting
    - class_and_pair_balanced: class_balanced * inverse-frequency pair weighting
    """
    w = np.ones(y_train.shape[0], dtype=float)

    if mode in {"class_balanced", "class_and_pair_balanced"}:
        classes, class_counts = np.unique(y_train, return_counts=True)
        n = float(y_train.shape[0])
        k = float(classes.size)
        class_w = {int(c): (n / (k * float(cnt))) ** class_weight_power for c, cnt in zip(classes, class_counts)}
        w *= np.array([class_w[int(c)] for c in y_train], dtype=float)

    if mode == "class_and_pair_balanced":
        pairs, pair_counts = np.unique(group_train, return_counts=True)
        n = float(group_train.shape[0])
        g = float(pairs.size)
        pair_w = {int(p): (n / (g * float(cnt))) ** pair_weight_power for p, cnt in zip(pairs, pair_counts)}
        w *= np.array([pair_w[int(p)] for p in group_train], dtype=float)

    # Normalize to mean 1 so solver scale is stable across folds.
    mean_w = float(np.mean(w))
    if mean_w > 0:
        w = w / mean_w
    return w


def main() -> None:
    parser = argparse.ArgumentParser(description="Score-only multiclass classifier for simulation interaction levels")
    parser.add_argument("--data_dir", required=True, help="Dir with reduced2_exp.txt, pos.txt, ligand_recptor_pairs_sim.csv")
    parser.add_argument("--sim_root", required=True, help="Dir with pair_<i>/interaction_<size>/*_sim.npy")
    parser.add_argument("--output_dir", required=True, help="Output root dir")
    parser.add_argument("--pair_indices", default="0-14", help="e.g. 0-14 or 0,1,2")
    parser.add_argument("--bootstrap_idx", type=int, default=0)
    parser.add_argument("--interaction_sizes", nargs="+", type=float, default=[1e-6, 0.25, 0.5, 0.75, 0.99])
    parser.add_argument("--n_perm", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--subset_mode", choices=["all", "target_ligand"], default="target_ligand")
    parser.add_argument(
        "--baseline_interaction",
        type=float,
        default=None,
        help="Treat as class 0. Default=min(interaction_sizes).",
    )
    parser.add_argument(
        "--max_interaction",
        type=float,
        default=None,
        help="Treat as class 2. Default=max(interaction_sizes).",
    )
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument(
        "--lr_class_weight",
        choices=["balanced", "none"],
        default="balanced",
        help="Class weighting inside LogisticRegression. Use 'none' when relying on sample_weight mode.",
    )
    parser.add_argument(
        "--sample_weight_mode",
        choices=["none", "class_balanced", "class_and_pair_balanced"],
        default="none",
        help="Optional fold-level sample weights passed to model.fit().",
    )
    parser.add_argument(
        "--class_weight_power",
        type=float,
        default=1.0,
        help="Exponent for class balancing in sample weights.",
    )
    parser.add_argument(
        "--pair_weight_power",
        type=float,
        default=1.0,
        help="Exponent for pair balancing in sample weights (class_and_pair_balanced mode).",
    )
    args = parser.parse_args()

    import run_auroc_validation as rav

    data_dir = Path(args.data_dir).resolve()
    sim_root = Path(args.sim_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    pair_db = pd.read_csv(data_dir / "ligand_recptor_pairs_sim.csv", index_col=0)
    pair_indices = parse_pair_indices(args.pair_indices)

    baseline_interaction = (
        float(args.baseline_interaction)
        if args.baseline_interaction is not None
        else float(min(args.interaction_sizes))
    )
    max_interaction = (
        float(args.max_interaction)
        if args.max_interaction is not None
        else float(max(args.interaction_sizes))
    )
    if np.isclose(baseline_interaction, max_interaction):
        raise ValueError("baseline_interaction equals max_interaction; cannot build ternary labels")

    all_rows = []
    for p in pair_indices:
        target_pair = pair_db.index[p]
        target_ligand = str(pair_db.loc[target_pair, "L"])
        target_receptors = []
        for c in ("R1", "R2"):
            if c in pair_db.columns and pd.notna(pair_db.loc[target_pair, c]):
                v = str(pair_db.loc[target_pair, c]).strip()
                if v:
                    target_receptors.append(v)
        if not target_receptors:
            raise RuntimeError(f"No receptor found for pair_index={p}")

        pair_out = output_root / f"pair_{p}"
        pair_out.mkdir(parents=True, exist_ok=True)

        print(
            f"[INFO] pair_index={p}, bootstrap_idx={args.bootstrap_idx}, "
            f"target_ligand={target_ligand}, target_receptors={target_receptors}"
        )

        work_data_dir = rav.prepare_work_data_dir(
            data_dir=data_dir,
            work_data_dir=pair_out / "work_data",
            target_ligand=target_ligand,
            target_receptor=target_receptors[0],
        )

        for i, size in enumerate(args.interaction_sizes):
            score_seed = int(args.seed + p * 10000 + i * 1000)
            sim_path = find_sim_file(
                sim_root=sim_root,
                pair_index=p,
                interaction_size=float(size),
                bootstrap_idx=args.bootstrap_idx,
            )
            sim = np.load(sim_path).astype(float).reshape(-1)

            adata = rav.make_adata_with_simulated_ligand(work_data_dir, sim, target_ligand)
            scored = rav.run_spatialdm_scores_only(adata=adata, n_perm=args.n_perm, seed=score_seed)

            cond = scored[
                ["pair_id", "score_neglog10_perm_pval", "perm_pval", "global_I", "ligand_members", "receptor_members"]
            ].copy()
            cond = cond.rename(columns={"pair_id": "sample_id", "score_neglog10_perm_pval": "pred_score"})
            cond["pair_index"] = int(p)
            cond["bootstrap_idx"] = int(args.bootstrap_idx)
            cond["interaction_size"] = float(size)
            cond["target_ligand"] = target_ligand
            all_rows.append(cond)

    full_df = pd.concat(all_rows, ignore_index=True)
    full_df["interaction_class"] = assign_ternary_label(
        full_df["interaction_size"], baseline_interaction=baseline_interaction, max_interaction=max_interaction
    )
    class_name_map = {0: "baseline", 1: "intermediate", 2: "max"}
    full_df["interaction_class_name"] = full_df["interaction_class"].map(class_name_map)
    full_df.to_csv(output_root / "multiclass_samples_full.csv", index=False)

    subset_df = select_subset_per_pair(full_df, mode=args.subset_mode)
    subset_df.to_csv(output_root / "multiclass_samples_subset.csv", index=False)

    # Sanity: all 3 classes should exist for the requested task.
    present_classes = sorted(subset_df["interaction_class"].unique().tolist())
    if len(present_classes) < 3:
        raise RuntimeError(
            f"Need 3 classes for ternary classification; found classes={present_classes}. "
            f"Check interaction_sizes and baseline/max settings."
        )

    X = build_feature_matrix(subset_df)
    y = subset_df["interaction_class"].to_numpy(dtype=int)
    groups = subset_df["pair_index"].to_numpy(dtype=int)

    n_groups = np.unique(groups).size
    n_splits = max(2, min(int(args.n_splits), n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    max_iter=2000,
                    multi_class="multinomial",
                    solver="lbfgs",
                    class_weight=(None if args.lr_class_weight == "none" else "balanced"),
                    random_state=args.seed,
                ),
            ),
        ]
    )

    classes = [0, 1, 2]
    fold_rows: List[Dict[str, float]] = []
    pred_rows: List[pd.DataFrame] = []
    fold_id = 0
    for tr, te in gkf.split(X, y, groups=groups):
        fold_id += 1
        y_train = y[tr]
        y_test = y[te]
        if np.unique(y_train).size < 3:
            # Keep rough draft robust: skip pathological fold.
            continue

        sample_weight = compute_training_sample_weights(
            y_train=y_train,
            group_train=groups[tr],
            mode=args.sample_weight_mode,
            class_weight_power=float(args.class_weight_power),
            pair_weight_power=float(args.pair_weight_power),
        )
        fit_kwargs = {"lr__sample_weight": sample_weight} if args.sample_weight_mode != "none" else {}
        clf.fit(X.iloc[tr], y_train, **fit_kwargs)
        proba = clf.predict_proba(X.iloc[te])
        y_pred = clf.predict(X.iloc[te])

        fold_rows.append(
            {
                "fold": fold_id,
                "n_test": int(te.size),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
                "macro_ovr_auc": safe_macro_ovr_auc(y_test, proba, classes=classes),
            }
        )

        part = subset_df.iloc[te][
            ["pair_index", "sample_id", "interaction_size", "interaction_class", "interaction_class_name"]
        ].copy()
        part["fold"] = fold_id
        part["y_pred"] = y_pred
        part["p_baseline"] = proba[:, classes.index(0)]
        part["p_intermediate"] = proba[:, classes.index(1)]
        part["p_max"] = proba[:, classes.index(2)]
        pred_rows.append(part)

    if not fold_rows:
        raise RuntimeError("No valid CV folds completed. Try more pairs or fewer splits.")

    metrics_df = pd.DataFrame(fold_rows).sort_values("fold")
    metrics_df.to_csv(output_root / "multiclass_cv_metrics.csv", index=False)

    pred_df = pd.concat(pred_rows, ignore_index=True)
    pred_df.to_csv(output_root / "multiclass_cv_predictions.csv", index=False)

    # Confusion matrix over out-of-fold predictions.
    cm = confusion_matrix(
        pred_df["interaction_class"].to_numpy(dtype=int),
        pred_df["y_pred"].to_numpy(dtype=int),
        labels=classes,
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{class_name_map[c]}" for c in classes],
        columns=[f"pred_{class_name_map[c]}" for c in classes],
    )
    cm_df.to_csv(output_root / "multiclass_confusion_matrix.csv")

    summary = pd.DataFrame(
        [
            {
                "n_rows_full": int(full_df.shape[0]),
                "n_rows_subset": int(subset_df.shape[0]),
                "n_pairs": int(np.unique(subset_df["pair_index"]).size),
                "subset_mode": args.subset_mode,
                "baseline_interaction": float(baseline_interaction),
                "max_interaction": float(max_interaction),
                "interaction_sizes": ",".join(str(x) for x in args.interaction_sizes),
                "mean_accuracy": float(metrics_df["accuracy"].mean()),
                "mean_balanced_accuracy": float(metrics_df["balanced_accuracy"].mean()),
                "mean_macro_f1": float(metrics_df["macro_f1"].mean()),
                "mean_macro_ovr_auc": float(metrics_df["macro_ovr_auc"].mean(skipna=True)),
                "lr_class_weight": args.lr_class_weight,
                "sample_weight_mode": args.sample_weight_mode,
                "class_weight_power": float(args.class_weight_power),
                "pair_weight_power": float(args.pair_weight_power),
            }
        ]
    )
    summary.to_csv(output_root / "multiclass_summary.csv", index=False)

    class_counts = (
        subset_df.groupby(["interaction_class", "interaction_class_name"]).size().reset_index(name="n_rows")
    )
    class_counts.to_csv(output_root / "multiclass_class_counts.csv", index=False)

    print("\n=== Multiclass Summary ===")
    print(summary.to_string(index=False))
    print("\n=== Class Counts ===")
    print(class_counts.to_string(index=False))
    print(f"\n[INFO] Saved: {output_root}")


if __name__ == "__main__":
    main()
