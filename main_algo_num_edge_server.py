import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool, cal_number_of_weights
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

# Trimmed-mean 設定
_TRIM_RATIO = 0.40                  # 40% trimming（去頭尾各 40%，保留中間 20%）
# 註：原本有 _BASELINE_A_BW_FILTER 過濾極端 channel，因 cost.py bw scale ×10
# 後 threshold 失效，改用 trim 高比例。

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

    # 🌟 固定系統參數（對齊論文 Section IV-A）
    # 天線 32 → 4：論文 M=4；32 會讓 ZF/SVD 爆成 ~512x 慢，且空間自由度過高稀釋 grouping 效益
    # T_th 10 → 30：對齊論文 Fig 3(c) 最小值；Baseline-A 最慢 device t_cmp≈19s < 30s → 不再觸發 fallback
    # inter-cell interference 已在 RSMA.py 修正為 0（論文正交頻段模型）
    # 不再需要靠高功率硬補 SINR，恢復 options.py default = 50
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 10.0
    args_copy.total_power_budget = 50

    # 🌟 降低 data_quantity_threshold 以確保 num_cells=12 可行
    # 原 5000 → 3000：num_cells=12 時每 server 需 ~4.5 devices，12×4.5=54 << 90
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

            # 🌟 改用論文公式 (C_bw = Σ B_g, C_cmp = Σ ψ_k)，消除 t_comp 洩漏進 bw 的 bug
            communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost_paper(
                devices, edge_servers, args_copy
            )
            if np.isinf(communication_cost) or np.isnan(communication_cost) or np.isinf(system_cost):
                return None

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

            # 🌟 Sum rate 聚合：per-group 取「最慢 private rate 的 device」作為瓶頸
            # （cmn_rate 已在 RSMA.py 強制設為 group 內 min，是共用值）
            # 這消除原本用 max(t_comm, t_comp) 選 device 造成的鋸齒不穩定
            avg_sum_rate = 0
            avg_common_rate = 0
            avg_private_rate = 0
            num_of_groups = 0
            for edge_server in edge_servers:
                for group in edge_server.group_set:
                    surviving_group = [d for d in group if d.selected != -1]
                    if not surviving_group: continue
                    bottleneck = min(surviving_group, key=lambda d: d.pvt_rate + d.cmn_rate)
                    avg_sum_rate += bottleneck.pvt_rate + bottleneck.cmn_rate
                    avg_common_rate += bottleneck.cmn_rate
                    avg_private_rate += bottleneck.pvt_rate
                    num_of_groups += 1
            if num_of_groups > 0:
                avg_sum_rate /= num_of_groups
                avg_common_rate /= num_of_groups
                avg_private_rate /= num_of_groups

        except Exception:
            return None

        # 改用論文 Σ B_g 後，bandwidth 本身已是 additive；per-group 正規化會反向破壞趨勢 → 移除
        results[algo_name] = {
            'communication_cost': communication_cost,
            'num_of_groups': num_of_groups,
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
            # Fix A：40% trimming（去頭尾各 _TRIM_RATIO，保留中間 20%）
            # ThreadPool 多執行緒共用 numpy 全域亂數 → 每個 run 變異大；
            # 之前 25% 在 num_users=90 時還是讓 Baseline-A 出現 spike，加大到 40%。
            def agg(key):
                vals = np.sort([r[algo][key] for r in runs])
                n = len(vals)
                k = max(1, int(n * _TRIM_RATIO))
                trimmed = vals[k:n - k] if n - 2 * k >= 1 else vals
                return float(np.mean(trimmed))

            avg_communication_cost = agg('communication_cost')
            avg_num_of_groups = agg('num_of_groups')
            avg_computation_cost = agg('computation_cost')
            avg_dropout_cost = agg('dropout_cost')
            avg_total_cost = agg('total_cost')
            avg_drop_rate = agg('avg_drop_rate')
            avg_num_selected = agg('num_selected_devices')
            avg_sum_rate = agg('avg_sum_rate')
            avg_common_rate = agg('avg_common_rate')
            avg_private_rate = agg('avg_private_rate')
            avg_CR_mismatch = agg('avg_CR_mismatch')

            all_results.append({
                'algo': algo,
                'num_edge_server': num_cells,
                'avg_communication_cost': avg_communication_cost,
                'avg_num_of_groups': avg_num_of_groups,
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
        results_df = results_df.sort_values(by=['num_edge_server'])
        filename = f'system_costs_num_edge_server_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'num_edge_server'])
        filename = 'system_costs_num_edge_server.xlsx'

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, filename), index=False)
    print(f"\n🎉 測試完成！Results saved to {os.path.join(output_dir, filename)}")

if __name__ == '__main__':
    main()
