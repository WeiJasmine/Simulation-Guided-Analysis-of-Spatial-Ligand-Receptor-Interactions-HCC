#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_25pairs_simulation.sh
#
# Optional env overrides:
#   BASE_DIR=/path/to/tutorial/simulation
#   SIM_ENV=py38
#   DATA_DIR=/path/to/data_working
#   OUT_ROOT=/path/to/output_root
#   PAIR_START=0
#   PAIR_END=24
#   BOOTSTRAP_IDX=0
#   NORMALIZATION=quantile
#   INTERACTIONS="1e-6 0.99"
#   NUMBA_CACHE_DIR=/tmp/numba_cache
#   MPLCONFIGDIR=/tmp/mpl
#   SKIP_TRAINING=1
#   SVCA_DIR=/path/to/SVCA

BASE_DIR="${BASE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SIM_ENV="${SIM_ENV:-py38}"
DATA_DIR="${DATA_DIR:-$BASE_DIR/server_transfer_bundle_20260326/data_working}"
OUT_ROOT="${OUT_ROOT:-$BASE_DIR/new_sim_py38_pairs0_24_b0_i1e6_i099}"
PAIR_START="${PAIR_START:-0}"
PAIR_END="${PAIR_END:-24}"
BOOTSTRAP_IDX="${BOOTSTRAP_IDX:-0}"
NORMALIZATION="${NORMALIZATION:-quantile}"
INTERACTIONS="${INTERACTIONS:-1e-6 0.99}"
NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"
SKIP_TRAINING="${SKIP_TRAINING:-0}"
SVCA_DIR="${SVCA_DIR:-}"

SIM_SCRIPT="$BASE_DIR/simulation_code.py"

if [[ ! -f "$SIM_SCRIPT" ]]; then
  echo "[ERROR] simulation script not found: $SIM_SCRIPT" >&2
  exit 1
fi

for need in reduced2_exp.txt pos.txt ligand_recptor_pairs_sim.csv; do
  if [[ ! -f "$DATA_DIR/$need" ]]; then
    echo "[ERROR] missing input file: $DATA_DIR/$need" >&2
    exit 1
  fi
done

mkdir -p "$OUT_ROOT" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
: > "$OUT_ROOT/failures.csv"

echo "[INFO] BASE_DIR=$BASE_DIR"
echo "[INFO] DATA_DIR=$DATA_DIR"
echo "[INFO] OUT_ROOT=$OUT_ROOT"
echo "[INFO] SIM_ENV=$SIM_ENV"
echo "[INFO] PAIR range: $PAIR_START..$PAIR_END"
echo "[INFO] INTERACTIONS=$INTERACTIONS"
echo "[INFO] SKIP_TRAINING=$SKIP_TRAINING"
if [[ -n "$SVCA_DIR" ]]; then
  echo "[INFO] SVCA_DIR=$SVCA_DIR"
fi
echo "[INFO] start: $(date)"

for p in $(seq "$PAIR_START" "$PAIR_END"); do
  rm -rf "$OUT_ROOT/pair_${p}"
  for s in $INTERACTIONS; do
    out="$OUT_ROOT/pair_${p}/interaction_${s}"
    mkdir -p "$out"
    log="$out/sim.log"
    echo "[SIM] pair=$p interaction=$s"
    cmd=(conda run -n "$SIM_ENV" python "$SIM_SCRIPT"
      --data_dir "$DATA_DIR"
      --output_dir "$out"
      --pair_index "$p"
      --bootstrap_idx "$BOOTSTRAP_IDX"
      --normalization "$NORMALIZATION"
      --interactions_size "$s"
    )
    if [[ "$SKIP_TRAINING" == "1" ]]; then
      cmd+=(--skip_training)
    fi
    if ! NUMBA_CACHE_DIR="$NUMBA_CACHE_DIR" MPLCONFIGDIR="$MPLCONFIGDIR" SVCA_DIR="$SVCA_DIR" SIM_SKIP_TRAINING="$SKIP_TRAINING" \
      "${cmd[@]}" > "$log" 2>&1; then
      echo "$p,$s" >> "$OUT_ROOT/failures.csv"
    fi
  done
done

echo "[INFO] end: $(date)"
echo "[INFO] failures (empty means success):"
cat "$OUT_ROOT/failures.csv"
echo "[INFO] output: $OUT_ROOT"
