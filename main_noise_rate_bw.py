"""
main_noise_rate_bw.py
=====================
直接照搬 main_algo_noise_power.py 的結構，唯一差別：xlsx 只輸出 common rate 與
bandwidth cost 兩個欄位。其他都跟原 main 一模一樣，速度也跟原 main 一樣。
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_system_cost_paper
from utils.social import generate_social_weight_matrix
from utils.RSMA import system_update
import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import copy
import random
from Baseline.baseline_algo import baseline_A, baseline_B, baseline_C, baseline_D


def dbm_per_hz_to_noise_power(dbm_per_hz, bandwidth_hz=2e7):
    return (10 ** ((dbm_per_hz - 30) / 10.0)) * bandwidth_hz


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


def single_run(args, noise_dbm_per_hz, mask_pool, dropout_correlation_table_pool, base_seed=0):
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
    args_copy.noise_power = dbm_per_hz_to_noise_power(noise_dbm_per_hz)
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 50.0
    args_copy.total_power_budget = 50
    args_copy.data_quantity_threshold = 3000
    args_copy.data_class_threshold = 0.1
    args_copy.data_balance_threshold = 3000

    _reseed_all(base_seed * 7919 + 1)
    init_ret = initialize_system(args_copy.num_users, args_copy.num_cells, args_copy.cell_radius, args_copy.num_antennas)
    if isinstance(init_ret, tuple) and len(init_ret) == 2:
        association_map, correlation_tables = init_ret
        if correlation_tables is None:
            correlation_tables = compute_spatial_correlation_table_custom(association_map)
    else:
        association_map = init_ret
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

            # device-weighted common rate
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
    noise_dbm_values = [-200, -190, -180, -170, -160]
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

    for noise_dbm in tqdm(noise_dbm_values, desc="Processing noise_dbm_per_hz"):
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
                    executor.submit(single_run, args, noise_dbm, mask_pool, dropout_correlation_table_pool, base_seed=i)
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
            print(f"Failed to get results for noise_dbm_per_hz={noise_dbm}"); continue

        print(f"noise_dbm_per_hz={noise_dbm}: collected {success_count}/{num_runs} runs")

        for algo in algorithms_to_process:
            def agg(key):
                vals = [r[algo][key] for r in runs]
                return float(np.median(vals))
            all_results.append({
                'algo': algo,
                'noise_dbm_per_hz': noise_dbm,
                'avg_common_rate':         agg('avg_common_rate'),
                'avg_communication_cost':  agg('communication_cost'),
            })

    results_df = pd.DataFrame(all_results)
    if hasattr(args, 'specific_algo') and args.specific_algo:
        results_df = results_df.sort_values(by=['noise_dbm_per_hz'])
        filename = f'system_costs_noise_rate_bw_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'noise_dbm_per_hz'])
        filename = 'system_costs_noise_rate_bw.xlsx'

    out_dir = 'results'
    os.makedirs(out_dir, exist_ok=True)
    results_df.to_excel(os.path.join(out_dir, filename), index=False)
    print(f"\n完成！Results saved to {os.path.join(out_dir, filename)}")


if __name__ == '__main__':
    main()
