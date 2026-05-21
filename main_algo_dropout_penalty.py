import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool, cal_number_of_weights
from utils.cost import cal_system_cost, device_bw_cost
from utils.social import generate_social_weight_matrix
from utils.RSMA import system_update
import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback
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

def single_run(args, penalty_val, mask_pool, dropout_correlation_table_pool, base_seed=0):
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

    # =====================================================================
    # x 軸變數：dropout_penalty
    # =====================================================================
    args_copy.dropout_penalty = penalty_val

    # 固定系統參數：與 main_algo_num_devices.py 一致
    args_copy.time_threshold = 5.0
    args_copy.total_power_budget = 5.0

    args_copy.data_quantity_threshold = 5000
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
            algo_func(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix)

            if algo_name in ['Baseline-A', 'Baseline-D']:
                for device in devices:
                    if device.selected != -1:
                        device.drop_rate = 0.0
                        device.drop_mask = device.different_drop_rate_masks[0.0]
                system_update(edge_servers, args_copy)

            communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args_copy)
            num_selected = sum(1 for d in devices if d.selected != -1)
            total_drop_rate = sum(device.drop_rate for device in devices if device.selected != -1)
            avg_drop_rate = total_drop_rate / num_selected if num_selected > 0 else 0

            total_CR_mismatch = 0
            for device in devices:
                if device.selected != -1:
                    common_part_size = cal_number_of_weights(device.cmn_part)
                    drop_mask_size = cal_number_of_weights(device.drop_mask)
                    if (device.cmn_rate + device.pvt_rate) > 0:
                        CR_mismatch = abs( (common_part_size / drop_mask_size) - (device.cmn_rate / (device.cmn_rate + device.pvt_rate)) )
                    else:
                        CR_mismatch = 0
                    total_CR_mismatch += CR_mismatch
            avg_CR_mismatch = total_CR_mismatch / num_selected if num_selected > 0 else 0

            avg_sum_rate = 0
            avg_common_rate = 0
            avg_private_rate = 0
            num_of_groups = 0
            for edge_server in edge_servers:
                for group in edge_server.group_set:
                    surviving_group = [d for d in group if d.selected != -1]
                    if not surviving_group: continue

                    max_bw_cost = float('-inf')
                    device_with_max_bw_cost = surviving_group[0]
                    for device in surviving_group:
                        bw_cost = device_bw_cost(device, args_copy)
                        if bw_cost > max_bw_cost:
                            max_bw_cost = bw_cost
                            device_with_max_bw_cost = device
                    avg_sum_rate += device_with_max_bw_cost.pvt_rate + device_with_max_bw_cost.cmn_rate
                    avg_common_rate += device_with_max_bw_cost.cmn_rate
                    avg_private_rate += device_with_max_bw_cost.pvt_rate
                    num_of_groups += 1
            if num_of_groups > 0:
                avg_sum_rate /= num_of_groups
                avg_common_rate /= num_of_groups
                avg_private_rate /= num_of_groups

        except Exception:
            return None

        results[algo_name] = {
            'communication_cost': communication_cost,
            'computation_cost': computation_cost,
            'dropout_cost': drop_rate_cost,
            'total_cost': system_cost,
            'avg_drop_rate': avg_drop_rate,
            'num_selected_devices': num_selected,
            'avg_sum_rate': avg_sum_rate,
            'avg_common_rate': avg_common_rate,
            'avg_private_rate': avg_private_rate,
            'avg_CR_mismatch': avg_CR_mismatch
        }
    return results

def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    num_runs = args.num_runs
    dropout_penalty_values = [0, 50, 100, 150, 200]
    max_workers = min(args.num_workers, num_runs, 4)
    print(f"Using {max_workers} worker processes for parallel execution")
    print(f"Fixed num_users for this experiment: {args.num_users}")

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

    batch_size = max_workers * 2
    max_retries = 5
    max_attempts = num_runs * max_retries
    total_batches = (max_attempts + batch_size - 1) // batch_size

    for penalty_val in tqdm(dropout_penalty_values, desc="Processing dropout_penalty"):
        print(f"\n=== Running dropout_penalty = {penalty_val} ===")
        runs = []
        success_count = 0

        for batch_idx in range(total_batches):
            if success_count >= num_runs:
                break
            start_seed = batch_idx * batch_size
            current_batch_size = min(batch_size, max_attempts - start_seed)
            if current_batch_size <= 0:
                break
            current_seeds = list(range(start_seed, start_seed + current_batch_size))

            print(f"Processing batch {batch_idx + 1}/{total_batches} (success {success_count}/{num_runs})")

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(single_run, args, penalty_val, mask_pool, dropout_correlation_table_pool, base_seed=s): s
                    for s in current_seeds
                }
                with tqdm(total=current_batch_size, desc=f"Batch {batch_idx + 1}") as pbar:
                    for future in as_completed(futures):
                        seed = futures[future]
                        try:
                            r = future.result(timeout=60)
                            if r is not None:
                                runs.append(r)
                                success_count += 1
                        except Exception as e:
                            tqdm.write(f"[ERROR] dropout_penalty={penalty_val}, seed={seed}: {e}")
                            tqdm.write(traceback.format_exc())
                        pbar.update(1)

        if not runs:
            print(f"[WARN] No successful seeds for dropout_penalty = {penalty_val} after {max_attempts} attempts, skipping")
            continue

        print(f"  x={penalty_val}: {success_count} success / {num_runs} attempted")

        for algo in algorithms_to_process:
            avg_communication_cost = sum(r[algo]['communication_cost'] for r in runs) / success_count
            avg_computation_cost = sum(r[algo]['computation_cost'] for r in runs) / success_count
            avg_dropout_cost = sum(r[algo]['dropout_cost'] for r in runs) / success_count
            avg_total_cost = sum(r[algo]['total_cost'] for r in runs) / success_count
            avg_drop_rate = sum(r[algo]['avg_drop_rate'] for r in runs) / success_count
            avg_num_selected = sum(r[algo]['num_selected_devices'] for r in runs) / success_count
            avg_sum_rate = sum(r[algo]['avg_sum_rate'] for r in runs) / success_count
            avg_common_rate = sum(r[algo]['avg_common_rate'] for r in runs) / success_count
            avg_private_rate = sum(r[algo]['avg_private_rate'] for r in runs) / success_count
            avg_CR_mismatch = sum(r[algo]['avg_CR_mismatch'] for r in runs) / success_count

            all_results.append({
                'algo': algo,
                'dropout_penalty': penalty_val,
                'avg_communication_cost': avg_communication_cost,
                'avg_computation_cost': avg_computation_cost,
                'avg_dropout_cost': avg_dropout_cost,
                'avg_total_cost': avg_total_cost,
                'avg_drop_rate': avg_drop_rate,
                'num_selected_devices': avg_num_selected,
                'avg_sum_rate': avg_sum_rate,
                'avg_common_rate': avg_common_rate,
                'avg_private_rate': avg_private_rate,
                'avg_CR_mismatch': avg_CR_mismatch
            })

    results_df = pd.DataFrame(all_results)

    if hasattr(args, 'specific_algo') and args.specific_algo:
        results_df = results_df.sort_values(by=['dropout_penalty'])
        filename = f'system_costs_dropout_penalty_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'dropout_penalty'])
        filename = 'system_costs_dropout_penalty.xlsx'

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, filename), index=False)
    print(f"\nResults saved to {os.path.join(output_dir, filename)}")

if __name__ == '__main__':
    main()
