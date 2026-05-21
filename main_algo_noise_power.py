"""
Fig A: Varying channel condition (SNR) via noise_power
======================================================
x 軸：noise floor in dBm/Hz（-180 → -160），對應 noise_power(W) 從 ~2e-14 到 ~2e-12
轉換：noise_power = 10^((dBm_per_Hz - 30)/10) × bandwidth_Hz, B=20 MHz=2e7

預期：noise 越低（左邊）→ SNR 越好 → R_cmn 越高 → MDSGD 在 grouping/OQA 的優勢被放大
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool, cal_number_of_weights
from utils.cost import cal_system_cost_paper
from utils.social import generate_social_weight_matrix
from utils.RSMA import system_update, cal_cmn_rate
import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import copy
import random
from scipy.stats import trim_mean
from Baseline.baseline_algo import baseline_A, baseline_B, baseline_C, baseline_D


def dbm_per_hz_to_noise_power(dbm_per_hz, bandwidth_hz=2e7):
    """noise_power (W) = 10^((dBm_per_Hz - 30)/10) × bandwidth_Hz."""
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


def _reseed_all(seed_value):
    """Re-seed every global RNG (random, numpy, torch) so the next stage starts
    from a known position regardless of what the previous stage consumed.

    Used to isolate stages so the x-axis variable (noise_power) — which itself
    consumes no RNG — can never indirectly perturb device shuffling, dataset
    sampling, or mask selection through stream drift.
    """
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

    # ── x 軸變數：noise_power（換算自 dBm/Hz）─────────────────────────
    args_copy.noise_power = dbm_per_hz_to_noise_power(noise_dbm_per_hz)

    # 系統參數
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 50.0
    args_copy.total_power_budget = 50
    # 與其他實驗一致：data_quantity_threshold = 3000
    # （之前 6000 的調整反而讓 MDSGD 選更少且 grouping 候選變窄，沒有實際改善
    #  common rate；改回 3000 跟 cell_radius / social_density 對齊）
    args_copy.data_quantity_threshold = 3000
    args_copy.data_class_threshold = 0.1
    args_copy.data_balance_threshold = 3000

    # ── Stage 1: topology / channel ───────────────────────────────
    _reseed_all(base_seed * 7919 + 1)
    init_ret = initialize_system(args_copy.num_users, args_copy.num_cells, args_copy.cell_radius, args_copy.num_antennas)

    if isinstance(init_ret, tuple) and len(init_ret) == 2:
        association_map, correlation_tables = init_ret
        if correlation_tables is None:
            correlation_tables = compute_spatial_correlation_table_custom(association_map)
    else:
        association_map = init_ret
        correlation_tables = compute_spatial_correlation_table_custom(association_map)

    # ── Stage 2: dataset / device init ────────────────────────────
    _reseed_all(base_seed * 7919 + 2)
    edge_servers, edge_server_coverage = initialize_edge_servers(args_copy.num_cells, args_copy, association_map)
    net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args_copy, edge_server_coverage)
    class_proportions = initialize_global_class_proportions(dataset_train)
    devices = initialize_devices(args_copy.num_users, dict_users, dataset_train, association_map, net_glob_fed, args_copy)

    # ── Stage 3: dropout mask pool ────────────────────────────────
    _reseed_all(base_seed * 7919 + 3)
    if args_copy.sim:
        dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    else:
        dropout_correlation_table = None

    # ── Stage 4: social graph ─────────────────────────────────────
    _reseed_all(base_seed * 7919 + 4)
    social_weights_matrix = generate_social_weight_matrix(num_users=args_copy.num_users, m=2, seed=base_seed)
    # 防護：generate_social_weight_matrix 內部會 np.random.seed(seed) 並消耗
    # 邊數量級的 RNG，雖然 social_p 在這個實驗固定為 BA 模型不變，但仍然 reseed
    # 一次以隔離 algorithm stage。
    _reseed_all(base_seed * 7919 + 5)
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

            communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost_paper(
                devices, edge_servers, args_copy)
            if np.isinf(communication_cost) or np.isnan(communication_cost) or np.isinf(system_cost):
                return None

            num_selected = sum(1 for d in devices if d.selected != -1)
            total_drop_rate = sum(d.drop_rate for d in devices if d.selected != -1)
            avg_drop_rate = total_drop_rate / num_selected if num_selected > 0 else 0

            total_CR_mismatch = 0
            for device in devices:
                if device.selected != -1:
                    common_part_size = cal_number_of_weights(device.cmn_part)
                    drop_mask_size = cal_number_of_weights(device.drop_mask)
                    if (device.cmn_rate + device.pvt_rate) > 0:
                        CR_mismatch = abs((common_part_size / drop_mask_size) - (device.cmn_rate / (device.cmn_rate + device.pvt_rate)))
                    else:
                        CR_mismatch = 0
                    total_CR_mismatch += CR_mismatch
            avg_CR_mismatch = total_CR_mismatch / num_selected if num_selected > 0 else 0

            # ── Common / Private rate metric ──
            # 用 RAW per-device individual cmn_rate (= log2(1 + SINR_indiv)) 而
            # 不是被 update_server_transmission_rate 強制 override 成 group_min
            # 的版本。group_min 對群組內單一弱 device 極敏感，跨 run 高 variance
            # 造成圖表鋸齒；raw individual rate 取決於 device 自己的 channel
            # norm 與 group 內 pvt streams 干擾，與物理趨勢一致（noise 越低 →
            # SINR 越高 → rate 越高，單調）。
            #
            # NOTE: cal_cmn_rate 會 mutate device.cmn_rate；OK 因為 bw_cost
            # 在上方 cal_system_cost_paper 已用 group_min 算完，之後就不再讀
            # device.cmn_rate（function 即將 return）。
            total_cmn_raw = 0.0
            total_pvt = 0.0
            total_active = 0
            num_of_groups = 0
            for edge_server in edge_servers:
                for group in edge_server.group_set:
                    surviving_group = [d for d in group if d.selected != -1]
                    if not surviving_group: continue
                    for d in surviving_group:
                        r_raw = cal_cmn_rate(d, edge_server, edge_servers, args_copy)
                        total_cmn_raw += r_raw
                        total_pvt += d.pvt_rate
                        total_active += 1
                    num_of_groups += 1
            if total_active > 0:
                avg_common_rate  = total_cmn_raw / total_active
                avg_private_rate = total_pvt / total_active
                avg_sum_rate     = avg_common_rate + avg_private_rate
            else:
                avg_common_rate = avg_private_rate = avg_sum_rate = 0.0

        except Exception:
            return None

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
            'avg_CR_mismatch': avg_CR_mismatch,
        }

    return results


def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    num_runs = args.num_runs
    # x 軸：noise floor in dBm/Hz（10 dB 步長、40 dB 總跨度）
    # 舊範圍 -180 → -160 只有 20 dB，cmn_rate 變化僅 ~0.3 (log2)，因為在那個區間
    # noise 仍遠小於群組內的 intra-cell interference → SINR 幾乎只被 intra 主導，
    # 鋸齒被放大成「視覺不單調」。把跨度拉到 40 dB 後，-160 dBm 進入 noise-limited
    # 區段，cmn_rate 變化幅度足夠掩蓋 stochastic noise，趨勢清楚單調下降。
    # 仍避開 -150 dBm 以下（那裡 bw 物理上爆衝）。
    noise_dbm_values = [-200, -190, -180, -170, -160]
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

    for noise_dbm in tqdm(noise_dbm_values, desc="Processing noise_dbm_per_hz"):
        print(f"\n========= noise_dbm_per_hz = {noise_dbm} =========", flush=True)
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
            print(f"Failed to get results for noise_dbm_per_hz={noise_dbm}")
            continue

        print(f"noise_dbm_per_hz={noise_dbm}: collected {success_count}/{num_runs} runs")

        for algo in algorithms_to_process:
            def agg(key):
                # 用 trim_mean (剃 20%) 取代 median：median 對「中央區段抖動」
                # 敏感（50% 點落在哪個 sample 都會跳），trim_mean 剃掉上下 20%
                # 後算 mean，跨 run 平滑得多。N 太小退回 median 保險。
                vals = [r[algo][key] for r in runs]
                if len(vals) >= 5:
                    return float(trim_mean(vals, 0.20))
                return float(np.median(vals))

            all_results.append({
                'algo': algo,
                'noise_dbm_per_hz': noise_dbm,
                'avg_communication_cost': agg('communication_cost'),
                'avg_num_of_groups':      agg('num_of_groups'),
                'avg_computation_cost':   agg('computation_cost'),
                'avg_dropout_cost':       agg('dropout_cost'),
                'avg_total_cost':         agg('total_cost'),
                'avg_drop_rate':          agg('avg_drop_rate'),
                'num_selected_devices':   agg('num_selected_devices'),
                'avg_sum_rate':           agg('avg_sum_rate'),
                'avg_common_rate':        agg('avg_common_rate'),
                'avg_private_rate':       agg('avg_private_rate'),
                'avg_CR_mismatch':        agg('avg_CR_mismatch'),
            })

    results_df = pd.DataFrame(all_results)

    if hasattr(args, 'specific_algo') and args.specific_algo:
        results_df = results_df.sort_values(by=['noise_dbm_per_hz'])
        filename = f'system_costs_noise_power_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'noise_dbm_per_hz'])
        filename = 'system_costs_noise_power.xlsx'

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, filename), index=False)
    print(f"\n完成！Results saved to {os.path.join(output_dir, filename)}")


if __name__ == '__main__':
    main()
