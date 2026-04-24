#!/usr/bin/env python3
"""
Run the original condition-level AUROC pipeline across bootstrap_* subdirectories.

This keeps the original pair-level classification pipeline intact and only adds a
thin orchestration layer for runs stored as:

  run_dir/bootstrap_<b>/pair_<p>/interaction_<size>/<p>_sim.npy
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PAIR_COL_CANDIDATES = ("pair_id", "pair_index", "pair_pos")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run original condition AUROC pipeline across nested bootstraps")
    p.add_argument("--run_dir", required=True, help="Run dir containing bootstrap_*/pair_*/interaction_*")
    p.add_argument("--data_dir", required=True, help="Input data dir for the original pipeline")
    p.add_argument("--output_dir", required=True, help="Output root")
    p.add_argument("--pair_file", default=None, help="Optional CSV/TSV/TXT with pair ids to analyze")
    p.add_argument("--pair_col", default=None, help="Optional pair id column name")
    p.add_argument("--bootstrap_indices", default=None, help="Optional subset like 0-4 or 0,2,4")
    p.add_argument("--interaction_sizes", nargs="+", type=float, default=[1e-6, 0.99])
    p.add_argument("--n_perm", type=int, default=30)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--subset_mode", choices=["all", "target_ligand"], default="target_ligand")
    p.add_argument("--baseline_interaction", type=float, default=None)
    p.add_argument(
        "--python_exe",
        default=sys.executable,
        help="Python executable used to launch run_condition_auroc_score_only.py",
    )
    p.add_argument(
        "--script_path",
        default=None,
        help="Path to run_condition_auroc_score_only.py. Defaults to same directory as this wrapper.",
    )
    p.add_argument(
        "--require_all_bootstraps",
        action="store_true",
        default=True,
        help="Restrict to pairs that are usable in every selected bootstrap (default: true).",
    )
    p.add_argument(
        "--allow_partial_bootstraps",
        action="store_true",
        help="Override default and allow each bootstrap to use only its locally usable pairs.",
    )
    p.add_argument("--dry_run", action="store_true", help="Print resolved plan without executing.")
    return p.parse_args()


def parse_pair_spec(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        lo, hi = int(a), int(b)
        if lo > hi:
            lo, hi = hi, lo
        return list(range(lo, hi + 1))
    return sorted({int(x.strip()) for x in spec.split(",") if x.strip()})


def detect_pair_col(df: pd.DataFrame, requested: Optional[str]) -> str:
    if requested is not None:
        if requested not in df.columns:
            raise ValueError(f"Requested pair column not found: {requested}. Available: {list(df.columns)}")
        return requested
    for c in PAIR_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"Could not detect pair column. Available: {list(df.columns)}")


def load_pair_ids_from_file(path: Path, pair_col: Optional[str]) -> List[int]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".list"}:
        values = [int(x.strip()) for x in path.read_text().splitlines() if x.strip()]
        return values
    sep = "\t" if suffix in {".tsv", ".tab"} else ","
    df = pd.read_csv(path, sep=sep)
    col = detect_pair_col(df, pair_col)
    return df[col].dropna().astype(float).astype(int).tolist()


def find_pair_list_file(run_dir: Path) -> Path:
    for name in ("prioritized_pairs.txt", "selected_pairs.txt"):
        fp = run_dir / name
        if fp.exists():
            return fp
    raise FileNotFoundError(f"No pair list file found in {run_dir}")


def deduplicate_preserve_order(values: Sequence[int]) -> List[int]:
    seen = set()
    out: List[int] = []
    for v in values:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def selected_bootstrap_dirs(run_dir: Path, bootstrap_spec: Optional[str]) -> List[Tuple[int, Path]]:
    dirs = []
    for bdir in sorted(run_dir.glob("bootstrap_*")):
        if not bdir.is_dir():
            continue
        idx = int(bdir.name.replace("bootstrap_", "", 1))
        dirs.append((idx, bdir))
    if not dirs:
        raise FileNotFoundError(f"No bootstrap_* dirs found under {run_dir}")
    if bootstrap_spec is None:
        return dirs
    keep = set(parse_pair_spec(bootstrap_spec))
    return [(idx, bdir) for idx, bdir in dirs if idx in keep]


def find_sim_file(pair_dir: Path, pair_id: int, interaction: float) -> Optional[Path]:
    if not pair_dir.exists():
        return None
    best = None
    for d in pair_dir.glob("interaction_*"):
        if not d.is_dir():
            continue
        try:
            level = float(d.name.replace("interaction_", "", 1))
        except ValueError:
            continue
        f = d / f"{pair_id}_sim.npy"
        if not f.exists():
            continue
        diff = abs(level - float(interaction))
        if best is None or diff < best[0]:
            best = (diff, f)
    if best is None:
        return None
    if best[0] > 1e-10 and not np.isclose(best[0], 0.0, atol=1e-8, rtol=1e-6):
        return None
    return best[1]


def pair_usable_in_bootstrap(bootstrap_dir: Path, pair_id: int) -> bool:
    pair_dir = bootstrap_dir / f"pair_{pair_id}"
    low = find_sim_file(pair_dir, pair_id, 1e-6)
    high = find_sim_file(pair_dir, pair_id, 0.99)
    return (low is not None) and (high is not None)


def modal_value(values: pd.Series) -> str:
    m = values.mode(dropna=True)
    if m.empty:
        return ""
    return str(m.iloc[0])


def build_command(
    python_exe: str,
    script_path: Path,
    data_dir: Path,
    sim_root: Path,
    output_dir: Path,
    pair_ids: Sequence[int],
    bootstrap_idx: int,
    interaction_sizes: Sequence[float],
    n_perm: int,
    seed: int,
    subset_mode: str,
    baseline_interaction: Optional[float],
) -> List[str]:
    cmd = [
        str(python_exe),
        str(script_path),
        "--data_dir",
        str(data_dir),
        "--sim_root",
        str(sim_root),
        "--output_dir",
        str(output_dir),
        "--pair_indices",
        ",".join(str(x) for x in pair_ids),
        "--bootstrap_idx",
        str(int(bootstrap_idx)),
        "--n_perm",
        str(int(n_perm)),
        "--seed",
        str(int(seed)),
        "--subset_mode",
        str(subset_mode),
        "--interaction_sizes",
        *[str(float(x)) for x in interaction_sizes],
    ]
    if baseline_interaction is not None:
        cmd.extend(["--baseline_interaction", str(float(baseline_interaction))])
    return cmd


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    script_path = (
        Path(args.script_path).resolve()
        if args.script_path is not None
        else Path(__file__).resolve().parent / "run_condition_auroc_score_only.py"
    )

    candidate_pairs = (
        load_pair_ids_from_file(Path(args.pair_file).resolve(), args.pair_col)
        if args.pair_file is not None
        else load_pair_ids_from_file(find_pair_list_file(run_dir), None)
    )
    candidate_pairs = deduplicate_preserve_order(candidate_pairs)

    bootstrap_dirs = selected_bootstrap_dirs(run_dir, args.bootstrap_indices)
    allow_partial = bool(args.allow_partial_bootstraps)

    usable_map = {}
    for idx, bdir in bootstrap_dirs:
        usable_map[idx] = [p for p in candidate_pairs if pair_usable_in_bootstrap(bdir, p)]

    if args.require_all_bootstraps and not allow_partial:
        common = set(candidate_pairs)
        for idx, _ in bootstrap_dirs:
            common &= set(usable_map[idx])
        selected_pairs = [p for p in candidate_pairs if p in common]
        per_bootstrap_pairs = {idx: selected_pairs[:] for idx, _ in bootstrap_dirs}
    else:
        selected_pairs = candidate_pairs[:]
        per_bootstrap_pairs = {idx: usable_map[idx] for idx, _ in bootstrap_dirs}

    selected_txt = output_dir / "selected_pairs_used.txt"
    selected_txt.write_text("\n".join(str(x) for x in selected_pairs) + "\n", encoding="utf-8")

    plan_rows = []
    for idx, _ in bootstrap_dirs:
        plan_rows.append(
            {
                "bootstrap_idx": idx,
                "n_candidate_pairs": len(candidate_pairs),
                "n_usable_pairs_here": len(usable_map[idx]),
                "n_pairs_to_run_here": len(per_bootstrap_pairs[idx]),
            }
        )
    plan_df = pd.DataFrame(plan_rows).sort_values("bootstrap_idx")
    plan_df.to_csv(output_dir / "bootstrap_plan.csv", index=False)

    print(f"[INFO] run_dir={run_dir}")
    print(f"[INFO] output_dir={output_dir}")
    print(f"[INFO] n_candidate_pairs={len(candidate_pairs)}")
    print(f"[INFO] n_selected_pairs_global={len(selected_pairs)}")
    print(f"[INFO] selected_pairs_file={selected_txt}")
    print(plan_df.to_string(index=False))

    if args.dry_run:
        return

    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str((output_dir / "_mplconfig").resolve())
    env.setdefault("NUMBA_DISABLE_JIT", "1")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    failed_bootstraps = []
    pair_level_frames = []

    for idx, bdir in bootstrap_dirs:
        pairs_here = per_bootstrap_pairs[idx]
        b_out = output_dir / f"bootstrap_{idx}"
        b_out.mkdir(parents=True, exist_ok=True)
        log_path = b_out / "run.log"

        if not pairs_here:
            failed_bootstraps.append({"bootstrap_idx": idx, "reason": "no_usable_pairs"})
            log_path.write_text("[WARN] no usable pairs for this bootstrap\n", encoding="utf-8")
            continue

        cmd = build_command(
            python_exe=args.python_exe,
            script_path=script_path,
            data_dir=data_dir,
            sim_root=bdir,
            output_dir=b_out,
            pair_ids=pairs_here,
            bootstrap_idx=idx,
            interaction_sizes=args.interaction_sizes,
            n_perm=args.n_perm,
            seed=args.seed,
            subset_mode=args.subset_mode,
            baseline_interaction=args.baseline_interaction,
        )

        proc = subprocess.run(
            cmd,
            cwd=str(script_path.parent),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            failed_bootstraps.append({"bootstrap_idx": idx, "reason": f"returncode_{proc.returncode}"})
            continue

        fp = b_out / "pair_level_summary.csv"
        if not fp.exists():
            failed_bootstraps.append({"bootstrap_idx": idx, "reason": "missing_pair_level_summary"})
            continue
        df = pd.read_csv(fp)
        df["bootstrap_idx_from_dir"] = idx
        pair_level_frames.append(df)

    if pair_level_frames:
        pair_level_all = pd.concat(pair_level_frames, ignore_index=True)
        pair_level_all.to_csv(output_dir / "pair_level_summary_all_bootstraps.csv", index=False)

        bootstrap_agg = (
            pair_level_all.groupby("bootstrap_idx_from_dir", as_index=False)
            .agg(
                n_pairs=("pair_index", "count"),
                mean_best_auroc=("best_condition_auroc_0_vs_max", "mean"),
                median_best_auroc=("best_condition_auroc_0_vs_max", "median"),
                mean_raw_auroc=("auroc_0_vs_max", "mean"),
                median_raw_auroc=("auroc_0_vs_max", "median"),
            )
            .sort_values("bootstrap_idx_from_dir")
        )
        bootstrap_agg.to_csv(output_dir / "bootstrap_level_aggregate.csv", index=False)

        pair_agg = (
            pair_level_all.groupby("pair_index", as_index=False)
            .agg(
                n_bootstrap_scored=("bootstrap_idx_from_dir", "count"),
                mean_best_condition_auroc_0_vs_max=("best_condition_auroc_0_vs_max", "mean"),
                median_best_condition_auroc_0_vs_max=("best_condition_auroc_0_vs_max", "median"),
                sd_best_condition_auroc_0_vs_max=("best_condition_auroc_0_vs_max", "std"),
                mean_auroc_0_vs_max=("auroc_0_vs_max", "mean"),
                mean_auroc_0_vs_max_flipped=("auroc_0_vs_max_flipped", "mean"),
                modal_best_condition_score_name=("best_condition_score_name", modal_value),
            )
            .sort_values(["mean_best_condition_auroc_0_vs_max", "mean_auroc_0_vs_max"], ascending=[False, False])
        )
        pair_agg.to_csv(output_dir / "pair_bootstrap_classification_aggregate.csv", index=False)

        overall = pd.DataFrame(
            [
                {
                    "n_bootstraps_requested": len(bootstrap_dirs),
                    "n_bootstraps_succeeded": int(bootstrap_agg.shape[0]),
                    "n_selected_pairs_global": len(selected_pairs),
                    "mean_of_bootstrap_mean_best_auroc": float(bootstrap_agg["mean_best_auroc"].mean()),
                    "median_of_bootstrap_mean_best_auroc": float(bootstrap_agg["mean_best_auroc"].median()),
                    "mean_pair_mean_best_auroc": float(pair_agg["mean_best_condition_auroc_0_vs_max"].mean()),
                    "frac_pair_mean_best_auroc_gt_0_8": float((pair_agg["mean_best_condition_auroc_0_vs_max"] >= 0.8).mean()),
                }
            ]
        )
        overall.to_csv(output_dir / "classification_overall_summary.csv", index=False)
    else:
        bootstrap_agg = pd.DataFrame()
        pair_agg = pd.DataFrame()
        overall = pd.DataFrame()

    qc = {
        "run_dir": str(run_dir),
        "n_candidate_pairs": len(candidate_pairs),
        "n_selected_pairs_global": len(selected_pairs),
        "n_bootstraps_requested": len(bootstrap_dirs),
        "n_bootstraps_succeeded": int(len(pair_level_frames)),
        "failed_bootstraps": failed_bootstraps,
    }
    (output_dir / "classification_qc.json").write_text(json.dumps(qc, indent=2))

    print(f"[OK] wrote classification results to: {output_dir}")
    if not overall.empty:
        print(overall.to_string(index=False))
    if failed_bootstraps:
        print("[WARN] failed bootstraps:")
        print(pd.DataFrame(failed_bootstraps).to_string(index=False))


if __name__ == "__main__":
    main()
