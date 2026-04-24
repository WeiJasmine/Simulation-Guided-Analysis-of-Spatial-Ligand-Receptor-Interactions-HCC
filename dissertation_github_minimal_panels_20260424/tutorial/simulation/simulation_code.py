import numpy as np
import pandas as pd
import os
import sys
import random

# Add parent directory to path for svca module
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # tutorial directory
svca_dir = os.path.join(parent_dir, '..', 'svca-master', 'SVCA')
if svca_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(svca_dir))

from svca.models.model1 import Model1
from svca.simulations.from_real import FromRealSimulation
from svca.util_functions import utils


def _matrix_debug_stats(name, arr):
    arr_np = np.asarray(arr)
    print(f"[DEBUG] {name}: shape={arr_np.shape}, dtype={arr_np.dtype}")
    if arr_np.size == 0:
        print(f"[DEBUG] {name}: empty array")
        return
    print(
        f"[DEBUG] {name}: min={np.nanmin(arr_np):.6g}, max={np.nanmax(arr_np):.6g}, "
        f"nan_count={np.isnan(arr_np).sum()}"
    )


def print_debug_context(positions, phenotype, kin_data):
    print("[DEBUG] ---------- Failure debug context ----------")
    _matrix_debug_stats("positions", positions)
    _matrix_debug_stats("phenotype", phenotype)
    _matrix_debug_stats("kin_data", kin_data)

    try:
        # Rough spatial kernel diagnostic used by SVCA-style models.
        pos = np.asarray(positions)
        if pos.ndim == 2 and pos.shape[0] > 0:
            diffs = pos[:, None, :] - pos[None, :, :]
            dists = np.sqrt(np.sum(diffs * diffs, axis=2))
            sigma = np.median(dists[dists > 0]) if np.any(dists > 0) else 1.0
            if sigma <= 0 or np.isnan(sigma):
                sigma = 1.0
            spatial_kernel = np.exp(-(dists ** 2) / (2 * sigma ** 2))
            _matrix_debug_stats("kernel_spatial", spatial_kernel)
    except Exception as kernel_err:
        print(f"[DEBUG] kernel_spatial build failed: {type(kernel_err).__name__}: {kernel_err}")

    try:
        kin = np.asarray(kin_data)
        if kin.ndim == 2 and kin.shape[1] > 0:
            kin_kernel = kin @ kin.T
            _matrix_debug_stats("kernel_kin", kin_kernel)
        else:
            print("[DEBUG] kernel_kin skipped: kin_data has zero columns or invalid shape")
    except Exception as kernel_err:
        print(f"[DEBUG] kernel_kin build failed: {type(kernel_err).__name__}: {kernel_err}")

    try:
        ph = np.asarray(phenotype).reshape(-1, 1)
        if ph.shape[0] > 0:
            phenotype_kernel = ph @ ph.T
            _matrix_debug_stats("kernel_phenotype", phenotype_kernel)
    except Exception as kernel_err:
        print(f"[DEBUG] kernel_phenotype build failed: {type(kernel_err).__name__}: {kernel_err}")
    print("[DEBUG] ------------------------------------------")


def load_data(data_dir, pair_index):
    # data directory
    db_path = os.path.join(data_dir, "ligand_recptor_pairs_sim.csv")
    expression_path = os.path.join(data_dir, 'reduced2_exp.txt')
    position_path = os.path.join(data_dir, 'pos.txt')

    # read in pairs
    pair_db = pd.read_csv(db_path, index_col=0)
    pair_names, phenotypes, positions = utils.read_data(expression_path, position_path)

    # for a specific target pair, choose ligand
    target_pair = pair_db.index[pair_index]
    # Get ligand name from the 'L' column
    ligand_name = pair_db.loc[target_pair, 'L']
    print(f"Processing pair: {target_pair}, ligand: {ligand_name}")

    # Find the ligand in gene names - need to handle string comparison properly
    pair_names_flat = pair_names.flatten()
    phenotype_mask = np.array([str(p) == str(ligand_name) for p in pair_names_flat])
    main_phenotype = phenotypes[:, phenotype_mask]

    # match receptor
    receptor_pairs = pair_db.loc[target_pair, ['R1', 'R2']].dropna().values
    selector = [str(p) in [str(r) for r in receptor_pairs] for p in pair_names_flat]
    kin_data = phenotypes[:, selector]

    return positions, main_phenotype, kin_data, target_pair


def apply_bootstrap_resample(positions, phenotype, kin_data, bootstrap_idx):
    """
    Apply cell-level bootstrap resampling so bootstrap_idx changes the simulation input.
    This creates true bootstrap variation instead of affecting only output filenames.
    """
    n = int(np.asarray(positions).shape[0])
    if n <= 0:
        raise ValueError("Cannot bootstrap empty positions array")

    b = int(bootstrap_idx)
    # Keep bootstrap sampling stable for a given bootstrap_idx across interaction sizes.
    # Using a fixed affine seed avoids coupling with SIM_SEED used for simulation randomness.
    bootstrap_seed = 1729 + 10007 * b
    rng = np.random.default_rng(bootstrap_seed)
    sample_idx = rng.integers(0, n, size=n)

    pos_b = np.asarray(positions)[sample_idx, :]
    ph_b = np.asarray(phenotype)[sample_idx, :]
    kin_b = np.asarray(kin_data)[sample_idx, :]

    print(
        f"[DEBUG] bootstrap resample: bootstrap_idx={b}, seed={bootstrap_seed}, "
        f"n_cells={n}, unique_sampled={np.unique(sample_idx).size}"
    )
    return pos_b, ph_b, kin_b


def run_simulation(positions, phenotype, kin_data, output_dir, pair_name, interactions_size=0.25):
    eps = 1e-6
    adjusted_size = float(interactions_size)
    if adjusted_size <= 0.0:
        adjusted_size = eps
        print(f"[WARN] interactions_size={interactions_size} is not allowed by SVCA; using {adjusted_size} instead.")
    elif adjusted_size >= 1.0:
        adjusted_size = 1.0 - eps
        print(f"[WARN] interactions_size={interactions_size} is not allowed by SVCA; using {adjusted_size} instead.")

    sim = FromRealSimulation(positions, phenotype.flatten(), kin_data)
    simulated_data = sim.simulate(interactions_size=adjusted_size)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{pair_name}_sim.npy")
    np.save(output_path, simulated_data)
    return simulated_data


def train_model(data, positions, kin_data, output_dir, pair_name, bootstrap_idx, normalization='standard', interactions_size=None):
    print("Creating Model1...")
    # train model in SVCA
    model = Model1(
        Y=data,
        positions=positions,
        norm=normalization,
        oos_predictions=0.2,
        cov_terms=['intrinsic', 'environmental'],
        kin_from=kin_data
    )

    print("Resetting params...")
    model.reset_params()
    print("Training GP...")
    model.train_gp(grid_size=10)

    print("Saving base results...")
    base_prefix = f"{pair_name}_{bootstrap_idx}_base"
    utils.write_variance_explained(model, output_dir, base_prefix)
    utils.write_LL(model, output_dir, base_prefix)

    # bring in interaction cov
    print("Adding interactions...")
    model.add_cov(['interactions'])
    print("Optimizing parameters...")
    best_params = optimize_parameters(model)
    model.gp.setParams(best_params)

    # save
    print("Saving final results...")
    final_prefix = f"{pair_name}_{bootstrap_idx}_final"
    utils.write_variance_explained(model, output_dir, final_prefix)
    print("Writing R2...")
    utils.write_r2(model, output_dir, final_prefix, interactions_size)
    return model


def optimize_parameters(model, n_trials=5):
    best_ll = np.inf
    best_params = None
    best_scales = None

    for _ in range(n_trials):
        params = {
            'intrinsic': model.intrinsic_cov.getParams() * np.random.uniform(0.8, 1.2),
            'environmental': model.environmental_cov.getParams() * np.random.uniform(0.8, 1.2),
            'noise': model.noise_cov.getParams() * np.random.uniform(0.8, 1.2),
            'interactions': model.interactions_cov.getParams() * np.random.uniform(0.8, 1.2) if hasattr(model, 'interactions_cov') else None
        }

        model.set_initCovs(params)
        model.reset_params()
        model.train_gp(grid_size=10)

        current_ll = model.gp.LML()
        # Ensure scalar comparison
        if isinstance(current_ll, np.ndarray):
            current_ll = float(current_ll.mean()) if current_ll.size > 1 else float(current_ll.flat[0])
        elif hasattr(current_ll, 'item'):
            current_ll = current_ll.item()
        if current_ll < best_ll:
            best_ll = current_ll
            best_params = model.gp.getParams()
            # 保存协方差项的 scale 值
            best_scales = {
                'intrinsic': model.intrinsic_cov.scale,
                'environmental': model.environmental_cov.scale,
                'noise': model.noise_cov.scale,
                'interactions': model.interactions_cov.scale if hasattr(model, 'interactions_cov') else 1.0
            }

    # 应用最佳 scale 值
    if best_scales is not None:
        model.intrinsic_cov.scale = best_scales['intrinsic']
        model.environmental_cov.scale = best_scales['environmental']
        model.noise_cov.scale = best_scales['noise']
        if hasattr(model, 'interactions_cov'):
            model.interactions_cov.scale = best_scales['interactions']

    return best_params


def main(data_dir, output_dir, pair_index, bootstrap_idx, normalization='quantile', interactions_size=0.25):
    # Optional deterministic mode for reproducible debugging.
    seed_raw = os.environ.get("SIM_SEED")
    if seed_raw is not None:
        seed = int(seed_raw)
        np.random.seed(seed)
        random.seed(seed)
        print(f"[DEBUG] SIM_SEED set: {seed}")

    print("Loading data...")
    positions, phenotype, kin_data, pair_name = load_data(data_dir, pair_index)
    positions, phenotype, kin_data = apply_bootstrap_resample(positions, phenotype, kin_data, bootstrap_idx)
    print(f"Data loaded: positions={positions.shape}, phenotype={phenotype.shape}")
    try:
        print("Running simulation...")
        simulated_data = run_simulation(positions, phenotype, kin_data, output_dir, pair_name, interactions_size=interactions_size)
        print("Training model...")
        train_model(simulated_data, positions, kin_data, output_dir, pair_name, bootstrap_idx, normalization, interactions_size)
        print("Done!")
    except Exception as e:
        print(f"[ERROR] Pipeline failed for pair={pair_name}, bootstrap={bootstrap_idx}: {type(e).__name__}: {e}")
        print_debug_context(positions, phenotype, kin_data)
        raise


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='SVCA Simulation Pipeline')
    parser.add_argument('--data_dir', required=True, help='Input data directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--pair_index', type=int, required=True, help='Index of target pair')
    parser.add_argument('--bootstrap_idx', type=int, default=1, help='Bootstrap iteration index')
    parser.add_argument('--normalization', default='quantile', help='Normalization method')
    parser.add_argument('--interactions_size', type=float, default=0.25, help='Interaction size for simulation')

    args = parser.parse_args()

    main(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        pair_index=args.pair_index,
        bootstrap_idx=args.bootstrap_idx,
        normalization=args.normalization,
        interactions_size=args.interactions_size
    )
