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
                    norm1 = np.linalg.norm(h1)
                    norm2 = np.linalg.norm(h2)
                    if norm1 == 0 or norm2 == 0:
                        corr = 0.0
                    else:
                        corr = float(np.abs(np.vdot(h1, h2)) / (norm1 * norm2))
                    correlation_tables[s][i][j] = corr
                except Exception:
                    pass
    return correlation_tables

def single_run(args, num_cells, mask_pool, dropout_correlation_table_pool, base_seed=0):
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    args_copy = copy.deepcopy(args)
    args_copy.num_cells = num_cells

    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 10.0
    args_copy.total_power_budget = 50

    args_copy.data_quantity_threshold = 3000
    args_copy.data_class_threshold = 0.1
    args_copy.data_balance_threshold = 3000

    init_ret = initialize_system(args_copy.num_users, args_copy.num_cells, args_copy.cell_radius, args_copy.num_antennas)

    if isinstance(init_ret, tuple) and len(init_ret) == 2:
        association_map, correlation_tables = init_ret
        if correlation_tables is None:
            correlation_tables = compute_spatial_correlation_table_custom(association_map)
    else:
        association_map = init_ret
        correlation_tables = compute_spatial_correlation_table_custom(association_map)

    edge_servers, edge_server_coverage = initialize_edge_servers(args_copy.num_cells, args_copy, association_map)
    net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args_copy, edge_server_coverage)
    class_proportions = initialize_global_class_proportions(dataset_train)
    devices = initialize_devices(args_copy.num_users, dict_users, dataset_train, association_map, net_glob_fed, args_copy)

    if args_copy.sim:
        dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    else:
        dropout_correlation_table = None

    social_weights_matrix = generate_social_weight_matrix(num_users=args_copy.num_users, m=2, seed=base_seed)
    devices_backup = copy.deepcopy(devices)
    edge_servers_backup = copy.deepcopy(edge_servers)

    for algo_name, algo_func in algo_list:
        devices = copy.deepcopy(devices_backup)
        edge_servers = copy.deepcopy(edge_servers_backup)

        try:
            if algo_name in ['MDSGD', 'Baseline-B']:
                algo_func(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix)
            else:
                algo_func(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, None)

            if algo_name in ['Baseline-A', 'Baseline-D']:
                for device in devices:
                    if device.selected != -1:
                        device.drop_rate = 0.0
                        device.drop_mask = device.different_drop_rate_masks[0.0]
                system_update(edge_servers, args_copy)

            communication_cost, _, _, system_cost = cal_system_cost_paper(
                devices, edge_servers, args_copy
            )
            if np.isinf(communication_cost) or np.isnan(communication_cost) or np.isinf(system_cost):
                return None

        except Exception:
            return None

        # 🌟 只留 bandwidth
        results[algo_name] = {
            'communication_cost': communication_cost,
        }
    return results

def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    num_runs = args.num_runs
    num_edge_server_values = [2, 4, 6, 8, 10]
    max_workers = min(args.num_workers, num_runs, 4)
    print(f"Using {max_workers} worker processes for parallel execution")

    all_results = []
    valid_algorithms = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
    if args.specific_algo:
        if args.specific_algo not in valid_algorithms:
            print(f"Error: Invalid algorithm '{args.specific_algo}'")
            return
        print(f"Running only algorithm: {args.specific_algo}")
    else:
        print(f"Running algorithms: {valid_algorithms}")

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)
    else:
        mask_pool, dropout_correlation_table_pool = None, None

    algorithms_to_process = [args.specific_algo] if hasattr(args, 'specific_algo') and args.specific_algo else valid_algorithms

    for num_cells in tqdm(num_edge_server_values, desc="Processing num_edge_server"):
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
                    executor.submit(single_run, args, num_cells, mask_pool, dropout_correlation_table_pool, base_seed=i)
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
            print(f"Failed to get results for num_edge_server={num_cells}")
            continue

        print(f"num_cells={num_cells}: collected {success_count}/{num_runs} runs")

        for algo in algorithms_to_process:
            def agg(key):
                vals = np.sort([r[algo][key] for r in runs])
                n = len(vals)
                k = max(1, int(n * 0.25))
                trimmed = vals[k:n - k] if n - 2 * k >= 1 else vals
                return float(np.mean(trimmed))

            avg_communication_cost = agg('communication_cost')

            all_results.append({
                'algo': algo,
                'num_edge_server': num_cells,
                'avg_communication_cost': avg_communication_cost,
            })

    results_df = pd.DataFrame(all_results)

    if hasattr(args, 'specific_algo') and args.specific_algo:
        results_df = results_df.sort_values(by=['num_edge_server'])
        filename = f'patch_bw_num_edge_server_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'num_edge_server'])
        filename = 'patch_bw_num_edge_server.xlsx'

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, filename), index=False)
    print(f"\n🎉 BW patch 完成！Results saved to {os.path.join(output_dir, filename)}")

if __name__ == '__main__':
    main()
