"""
main_radius_rate_bw.py
======================
直接照搬 main_algo_cell_radius.py 的結構，唯一差別：xlsx 只輸出 common rate
與 bandwidth cost 兩個欄位。其他都跟原 main 一模一樣，速度也跟原 main 一樣。
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_system_cost_paper
from utils.social import generate_social_weight_matrix
from utils.RSMA import system_update
import math
import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import copy
import random
from Baseline.baseline_algo import baseline_A, baseline_B, baseline_C, baseline_D


def init_system_for_radius_sweep(num_devices, num_cells, cell_radius, num_antennas, seed):
    """device 在自己 cell 內 (cell_id, r_norm, θ) 一次決定，
    只用 cell_radius scale 距離；fading / shadowing 用獨立 RNG 一次決定。"""
    rng = np.random.default_rng(seed * 1000003 + 17)
    area_size = 1000
    rows = 1
    for r in range(int(np.sqrt(num_cells)), 0, -1):
        if num_cells % r == 0:
            rows = r; break
    cols = num_cells // rows
    step_x = area_size / cols
    step_y = area_size / rows
    edge_positions = np.array([
        (j * step_x + step_x / 2.0, i * step_y + step_y / 2.0)
        for i in range(rows) for j in range(cols)
    ])

    cell_assign = rng.integers(0, num_cells, size=num_devices)
    r_norm      = np.sqrt(rng.random(num_devices))
    theta       = rng.uniform(0.0, 2.0 * np.pi, size=num_devices)
    fading_re   = rng.normal(0.0, 1.0, size=(num_devices, num_cells, num_antennas))
    fading_im   = rng.normal(0.0, 1.0, size=(num_devices, num_cells, num_antennas))
    shadow_db   = rng.normal(0.0, 1.0, size=(num_devices, num_cells))

    device_positions = np.zeros((num_devices, 2))
    for i in range(num_devices):
        cx, cy = edge_positions[cell_assign[i]]
        device_positions[i] = (
            cx + cell_radius * r_norm[i] * np.cos(theta[i]),
            cy + cell_radius * r_norm[i] * np.sin(theta[i]),
        )
    distances = np.linalg.norm(edge_positions[None, :, :] - device_positions[:, None, :], axis=2)

    association_map = []
    for dev_id in range(num_devices):
        connected_edges, connected_distances = [], []
        for edge_id in range(num_cells):
            if distances[dev_id, edge_id] <= cell_radius:
                connected_edges.append(edge_id)
                connected_distances.append(round(float(distances[dev_id, edge_id]), 2))
        if not connected_edges:
            nearest = int(np.argmin(distances[dev_id]))
            connected_edges = [nearest]
            connected_distances = [round(float(distances[dev_id, nearest]), 2)]
        gains = {}
        for idx, edge_id in enumerate(connected_edges):
            d = max(connected_distances[idx], 1.0)
            PL = 10 ** ((50 + 25 * math.log10(d)) / 10.0)
            sh = 10 ** (shadow_db[dev_id, edge_id] / 10.0)
            loss = np.sqrt(PL * sh)
            g = fading_re[dev_id, edge_id] + 1j * fading_im[dev_id, edge_id]
            gains[edge_id] = g / loss
        association_map.append({
            "device_id": dev_id,
            "connected_edge_server_ids": connected_edges,
            "distances": connected_distances,
            "channel_gains": gains,
        })
    return association_map


def compute_spatial_correlation_table_custom(association_map):
    correlation_tables = {}
    num_devices = len(association_map)
    servers = set()
    for d in association_map:
        servers.update(d['connected_edge_server_ids'])
    for s in servers:
        correlation_tables[s] = {i: {j: 0.0 for j in range(num_devices)} for i in range(num_devices)}
        for i in range(num_devices):
            if s not in association_map[i]['connected_edge_server_ids']: continue
            for j in range(num_devices):
                if s not in association_map[j]['connected_edge_server_ids']: continue
                try:
                    h1 = association_map[i]['channel_gains'][s]
                    h2 = association_map[j]['channel_gains'][s]
                    n1 = np.linalg.norm(h1); n2 = np.linalg.norm(h2)
                    correlation_tables[s][i][j] = float(np.abs(np.vdot(h1, h2)) / (n1 * n2)) if n1 and n2 else 0.0
                except Exception:
                    pass
    return correlation_tables


def _reseed_all(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value & 0xFFFFFFFF)
    torch.manual_seed(seed_value & 0xFFFFFFFF)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value & 0xFFFFFFFF)


def single_run(args, cell_radius, mask_pool, dropout_correlation_table_pool, base_seed=0):
    all_algorithms = {
        'MDSGD': MDSGD, 'Baseline-A': baseline_A, 'Baseline-B': baseline_B,
        'Baseline-C': baseline_C, 'Baseline-D': baseline_D,
    }
    if hasattr(args, 'specific_algo') and args.specific_algo:
        if args.specific_algo not in all_algorithms:
            raise ValueError(f"Algorithm '{args.specific_algo}' not found.")
        algo_list = [(args.specific_algo, all_algorithms[args.specific_algo])]
    else:
        algo_list = list(all_algorithms.items())
    results = {}

    seed = base_seed
    _reseed_all(seed)

    args_copy = copy.deepcopy(args)
    args_copy.cell_radius = cell_radius
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 50.0
    args_copy.total_power_budget = 50
    args_copy.data_quantity_threshold = 3000
    args_copy.data_class_threshold = 0.1
    args_copy.data_balance_threshold = 3000

    _reseed_all(base_seed * 7919 + 1)
    association_map = init_system_for_radius_sweep(
        args_copy.num_users, args_copy.num_cells,
        args_copy.cell_radius, args_copy.num_antennas, base_seed,
    )
    correlation_tables = compute_spatial_correlation_table_custom(association_map)

    _reseed_all(base_seed * 7919 + 2)
    edge_servers, edge_server_coverage = initialize_edge_servers(args_copy.num_cells, args_copy, association_map)
    net_glob_fed, dict_users, dataset_train, _ = Model_Dataset(args_copy, edge_server_coverage)
    class_proportions = initialize_global_class_proportions(dataset_train)
    devices = initialize_devices(args_copy.num_users, dict_users, dataset_train, association_map, net_glob_fed, args_copy)

    _reseed_all(base_seed * 7919 + 3)
    if args_copy.sim:
        dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    else:
        dropout_correlation_table = None

    _reseed_all(base_seed * 7919 + 4)
    social_weights_matrix = generate_social_weight_matrix(num_users=args_copy.num_users, m=2, seed=base_seed)
    _reseed_all(base_seed * 7919 + 5)

    devices_backup = copy.deepcopy(devices)
    edge_servers_backup = copy.deepcopy(edge_servers)

    for algo_name, algo_func in algo_list:
        devices = copy.deepcopy(devices_backup)
        edge_servers = copy.deepcopy(edge_servers_backup)
        try:
            if algo_name in ['MDSGD', 'Baseline-B']:
                algo_func(args_copy, devices, edge_servers, association_map, class_proportions,
                          correlation_tables, dropout_correlation_table, social_weights_matrix)
            else:
                algo_func(args_copy, devices, edge_servers, association_map, class_proportions,
                          correlation_tables, dropout_correlation_table, None)

            if algo_name in ['Baseline-A', 'Baseline-D']:
                for device in devices:
                    if device.selected != -1:
                        device.drop_rate = 0.0
                        device.drop_mask = device.different_drop_rate_masks[0.0]
                system_update(edge_servers, args_copy)

            communication_cost, _, _, system_cost = cal_system_cost_paper(devices, edge_servers, args_copy)
            if np.isinf(communication_cost) or np.isnan(communication_cost) or np.isinf(system_cost):
                return None

            cmn_sum, n_active = 0.0, 0
            for es in edge_servers:
                for group in es.group_set:
                    for d in group:
                        if d.selected != -1:
                            cmn_sum += float(d.cmn_rate)
                            n_active += 1
            avg_common_rate = cmn_sum / n_active if n_active > 0 else 0.0

        except Exception:
            return None

        results[algo_name] = {
            'communication_cost': communication_cost,
            'avg_common_rate': avg_common_rate,
        }

    return results


def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    num_runs = args.num_runs
    cell_radius_values = [200, 300, 400, 500, 600]
    max_workers = min(args.num_workers, num_runs, 4)
    print(f"Using {max_workers} worker processes for parallel execution")
    print(f"Fixed num_users for this experiment: {args.num_users}")

    all_results = []
    valid_algorithms = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
    if args.specific_algo:
        if args.specific_algo not in valid_algorithms:
            print(f"Error: Invalid algorithm '{args.specific_algo}'"); return
        print(f"Running only algorithm: {args.specific_algo}")
    else:
        print(f"Running algorithms: {valid_algorithms}")

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)
    else:
        mask_pool, dropout_correlation_table_pool = None, None

    algorithms_to_process = [args.specific_algo] if hasattr(args, 'specific_algo') and args.specific_algo else valid_algorithms

    for cell_radius in tqdm(cell_radius_values, desc="Processing cell_radius"):
        runs = []
        success_count = 0
        batch_size = max_workers * 2
        MAX_ATTEMPTS = 1200
        total_batches = (MAX_ATTEMPTS + batch_size - 1) // batch_size

        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, MAX_ATTEMPTS)
            current_batch_size = end_idx - start_idx

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(single_run, args, cell_radius, mask_pool, dropout_correlation_table_pool, base_seed=i)
                    for i in range(start_idx, end_idx)
                ]
                with tqdm(total=current_batch_size, desc=f"Batch {batch_idx + 1}") as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result(timeout=None)
                            if result is not None:
                                runs.append(result)
                                success_count += 1
                        except Exception:
                            pass
                        pbar.update(1)
                        if success_count >= num_runs:
                            break
                for f in futures:
                    if not f.done():
                        f.cancel()

            if success_count >= num_runs:
                break

        if success_count == 0:
            print(f"Failed to get results for cell_radius={cell_radius}"); continue

        print(f"cell_radius={cell_radius}: collected {success_count}/{num_runs} runs")

        for algo in algorithms_to_process:
            def agg(key):
                vals = [r[algo][key] for r in runs]
                return float(np.median(vals))
            all_results.append({
                'algo': algo,
                'cell_radius': cell_radius,
                'avg_common_rate':         agg('avg_common_rate'),
                'avg_communication_cost':  agg('communication_cost'),
            })

    results_df = pd.DataFrame(all_results)
    if hasattr(args, 'specific_algo') and args.specific_algo:
        results_df = results_df.sort_values(by=['cell_radius'])
        filename = f'system_costs_radius_rate_bw_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'cell_radius'])
        filename = 'system_costs_radius_rate_bw.xlsx'

    out_dir = 'results'
    os.makedirs(out_dir, exist_ok=True)
    results_df.to_excel(os.path.join(out_dir, filename), index=False)
    print(f"\n完成！Results saved to {os.path.join(out_dir, filename)}")


if __name__ == '__main__':
    main()
