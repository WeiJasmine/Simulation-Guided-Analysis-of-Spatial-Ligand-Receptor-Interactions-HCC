#!/usr/bin/env python
"""
Batch runner for prioritized ROI simulations.

This runner is written for Python 3.6 compatibility and does not assume any
particular simulation backend, as long as the target simulation script accepts:

  --data_dir
  --output_dir
  --pair_index
  --bootstrap_idx
  --normalization
  --interactions_size
"""

import argparse
import csv
import os
import subprocess
import sys


def parse_int_spec(raw):
    raw = str(raw).strip()
    if "-" in raw and "," not in raw:
        left, right = raw.split("-", 1)
        start = int(left)
        end = int(right)
        if start > end:
            start, end = end, start
        return list(range(start, end + 1))
    out = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            out.append(int(token))
    return out


def parse_float_list(raw):
    out = []
    for token in str(raw).replace(" ", ",").split(","):
        token = token.strip()
        if token:
            out.append(float(token))
    return out


def read_pair_positions(path):
    values = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                values.append(int(line))
    return values


def format_interaction(value):
    if value == int(value):
        return str(int(value))
    return "{0:g}".format(value)


def main():
    parser = argparse.ArgumentParser(description="Run prioritized ROI simulations in batch")
    parser.add_argument("--sim_script", required=True, help="Simulation python script to call on the server")
    parser.add_argument("--data_dir", required=True, help="Simulation input directory")
    parser.add_argument("--out_root", required=True, help="Output root directory")
    parser.add_argument("--pairs_file", required=True, help="Text file of pair positions to simulate")
    parser.add_argument("--bootstraps", default="0-4", help="Bootstrap indices, e.g. 0-4 or 0,1,2,3,4")
    parser.add_argument("--interactions", default="1e-6,0.99", help="Comma-separated interaction values")
    parser.add_argument("--normalization", default="quantile", help="Normalization argument for simulation script")
    parser.add_argument("--python_exe", default=sys.executable, help="Python executable for the simulation environment")
    parser.add_argument("--fail_fast", action="store_true", help="Stop on first failure")
    args = parser.parse_args()

    sim_script = os.path.abspath(args.sim_script)
    data_dir = os.path.abspath(args.data_dir)
    out_root = os.path.abspath(args.out_root)
    pairs_file = os.path.abspath(args.pairs_file)

    if not os.path.isfile(sim_script):
        raise IOError("Simulation script not found: {0}".format(sim_script))
    if not os.path.isdir(data_dir):
        raise IOError("Data directory not found: {0}".format(data_dir))
    if not os.path.isfile(pairs_file):
        raise IOError("Pairs file not found: {0}".format(pairs_file))

    if not os.path.isdir(out_root):
        os.makedirs(out_root)

    pair_positions = read_pair_positions(pairs_file)
    bootstraps = parse_int_spec(args.bootstraps)
    interactions = parse_float_list(args.interactions)

    failures_path = os.path.join(out_root, "failures.csv")
    selected_path = os.path.join(out_root, "selected_pairs.txt")
    with open(selected_path, "w") as f:
        for pair_pos in pair_positions:
            f.write(str(int(pair_pos)) + "\n")

    with open(failures_path, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["bootstrap_idx", "pair_pos", "interaction"])

    total = 0
    failed = 0
    for bootstrap_idx in bootstraps:
        for pair_pos in pair_positions:
            for interaction in interactions:
                total += 1
                inter_tag = format_interaction(interaction)
                out_dir = os.path.join(
                    out_root,
                    "bootstrap_{0}".format(int(bootstrap_idx)),
                    "pair_{0}".format(int(pair_pos)),
                    "interaction_{0}".format(inter_tag),
                )
                if not os.path.isdir(out_dir):
                    os.makedirs(out_dir)
                log_path = os.path.join(out_dir, "sim.log")

                cmd = [
                    args.python_exe,
                    sim_script,
                    "--data_dir",
                    data_dir,
                    "--output_dir",
                    out_dir,
                    "--pair_index",
                    str(int(pair_pos)),
                    "--bootstrap_idx",
                    str(int(bootstrap_idx)),
                    "--normalization",
                    args.normalization,
                    "--interactions_size",
                    str(interaction),
                ]

                print("[SIM] bootstrap={0} pair={1} interaction={2}".format(bootstrap_idx, pair_pos, inter_tag))
                with open(log_path, "w") as log_f:
                    ret = subprocess.call(cmd, stdout=log_f, stderr=subprocess.STDOUT)

                if ret != 0:
                    failed += 1
                    with open(failures_path, "a") as f:
                        writer = csv.writer(f)
                        writer.writerow([int(bootstrap_idx), int(pair_pos), inter_tag])
                    if args.fail_fast:
                        raise RuntimeError("Simulation failed at bootstrap={0}, pair={1}, interaction={2}".format(bootstrap_idx, pair_pos, inter_tag))

    print("[DONE] total_jobs={0}, failed={1}".format(total, failed))
    print("[INFO] output_root={0}".format(out_root))
    print("[INFO] failures_csv={0}".format(failures_path))


if __name__ == "__main__":
    main()
