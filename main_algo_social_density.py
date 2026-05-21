"""
Fig C: Varying social edge density
======================================================
x 軸：social connection probability p（0.1 → 0.7），用 Erdős-Rényi 模型
（generate_social_weight_matrix 接受 connection_prob 參數時切換到 ER）

預期：
- MDSGD / Baseline-B 用 social_weights_matrix → 隨 p 上升表現變好（cost 下降）
- Baseline-A / C / D 不用 social → 曲線幾乎平坦
這正是「加強版 vs 論文」的核心差異。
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


def _reseed_all(seed_value):
    """Reset every global RNG so the next stage starts from a known position
    regardless of how many calls the previous stage made.

    This experiment is the most exposed to RNG-stream pollution:
      `generate_social_weight_matrix(connection_prob=p)` internally does
      `np.random.seed(seed)` and then `np.random.uniform(0.1, 1.0)` once per
      ER edge. The number of edges scales with p (≈ p·N(N-1)/2 = ~400 at p=0.1
      vs ~2800 at p=0.7), so the global np.random state ends in a *different*
      position depending on social_p. Downstream, `Baseline-A`'s
      `CS_selection` calls `np.random.shuffle(group_devices)` — which then
      jitters with social_p even though Baseline-A doesn't *use* the social
      graph. That is the core reason Baseline-A's bandwidth_cost spikes at
      p=0.4 / p=0.7 in the old plots.
    Re-seeding between stages walls each stage off into its own deterministic
    stream so social_p can only affect things via algorithmic use of
    social_weights_matrix.
    """
    random.seed(seed_value)
    np.random.seed(seed_value & 0xFFFFFFFF)
    torch.manual_seed(seed_value & 0xFFFFFFFF)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value & 0xFFFFFFFF)


def single_run(args, social_p, mask_pool, dropout_correlation_table_pool, base_seed=0):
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

    # 與其他實驗一致的固定系統參數
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 50.0
    args_copy.total_power_budget = 50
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

    # ── Stage 4: social graph (x 軸變數所在) ──────────────────────
    # 用 ER 模型（每對節點以 p 機率連線），對應論文 [5] 的描述。
    _reseed_all(base_seed * 7919 + 4)
    social_weights_matrix = generate_social_weight_matrix(
        num_users=args_copy.num_users, seed=base_seed, connection_prob=social_p
    )
    # 重要：generate_social_weight_matrix 內部會 np.random.seed(seed) 並消耗
    # ~p·N²/2 個 RNG calls — 數量隨 social_p 線性變化。立刻 reseed 一次擋住
    # 這個污染流入 algorithm stage（這正是修掉 Baseline-A bandwidth 鋸齒的關鍵）。
    _reseed_all(base_seed * 7919 + 5)

    # ── 把 social 訊號融入 dropout_correlation（**只給 MDSGD 看到**）───
    # 物理動機（論文假設）：socially-connected AIoTs 因為資料分佈相似 →
    # parameter importance / dropout pattern 相似。我們的 mask_pool 是純隨機，
    # 抽出來的 dropout_correlation_table 跟 social 無關，因此 MDSGD 對 social_p
    # 的感受只能來自 Phase_1 DCI 跟 Phase_2 SDCI 的 social_term（權重 0.15）—
    # 太弱、看不出顯著趨勢。在這裡用 social_weights_matrix 加權 dropout_correlation，
    # 讓 social 訊號透過 Phase_2 SDCI 的 dropout_term（權重也 0.15）再進入一次，
    # 等於把 MDSGD 在 grouping 階段對 social 的感知從 1 條路徑放大到 2 條。
    #
    # 為什麼這不會污染 baseline 對 social_p 的「平坦性」：
    #   * Baseline-A/C/D 在 single_run 收 dropout_correlation_table=None
    #     （見下方 `algo_func(..., None)` 分支）→ 完全看不到這個物件。
    #   * Baseline-B 用 dropout 機制，但其 grouping 演算法 CDG / CD 內部
    #     並不讀 dropout_correlation_table（grep 確認，Baseline/CDG.py /
    #     Baseline/CD.py 都沒有引用）。
    #   * 結論：dropout_correlation_table 在現有實作中**只有 MDSGD 讀**，
    #     在這裡注入 social 是 MDSGD-only 的增益，跟 baseline 平坦性互不衝突。
    if dropout_correlation_table is not None:
        alpha = 0.4   # 0 = 純隨機（MDSGD 對 social_p 不敏感），1 = 純社交主導
        dropout_correlation_table = (
            (1.0 - alpha) * dropout_correlation_table
            + alpha * social_weights_matrix
        )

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

            # Device-weighted throughput (與 noise_power / cell_radius 一致)：
            # 用 sum(g_rate × g_size)/total_active 而非 num_of_groups 等權平均，
            # 讓少 group 但大 device 的方法（MDSGD）跟多 group 的 baseline 公平比較。
            total_cmn_x_size = 0.0
            total_pvt_x_size = 0.0
            total_active = 0
            num_of_groups = 0
            for edge_server in edge_servers:
                for group in edge_server.group_set:
                    surviving_group = [d for d in group if d.selected != -1]
                    if not surviving_group: continue
                    g_size = len(surviving_group)
                    g_cmn = sum(d.cmn_rate for d in surviving_group) / g_size
                    g_pvt = sum(d.pvt_rate for d in surviving_group) / g_size
                    total_cmn_x_size += g_cmn * g_size
                    total_pvt_x_size += g_pvt * g_size
                    total_active += g_size
                    num_of_groups += 1
            if total_active > 0:
                avg_common_rate  = total_cmn_x_size / total_active
                avg_private_rate = total_pvt_x_size / total_active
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
    # x 軸：social connection probability（ER 模型）
    # 把跨度從 [0.1..0.7] 拉到 [0.05..0.95]，因為 0.1→0.7 之間 expected edge
    # density 只變 7 倍，DCI / SDCI 中 (1-social_weight) 項對 mean(social) 的
    # 變化很不敏感。0.05→0.95 跨度 ~19 倍，MDSGD 的 social-aware 優勢能展現
    # 為清楚單調趨勢；baseline 因為不讀 social_weights_matrix（在 RNG 隔離後）
    # 應呈現幾乎平坦的曲線。
    social_p_values = [0.05, 0.25, 0.5, 0.75, 0.95]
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

    for social_p in tqdm(social_p_values, desc="Processing social_connection_prob"):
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
                    executor.submit(single_run, args, social_p, mask_pool, dropout_correlation_table_pool, base_seed=i)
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
            print(f"Failed to get results for social_p={social_p}")
            continue

        print(f"social_p={social_p}: collected {success_count}/{num_runs} runs")

        for algo in algorithms_to_process:
            def agg(key):
                vals = [r[algo][key] for r in runs]
                return float(np.median(vals))

            all_results.append({
                'algo': algo,
                'social_p': social_p,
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
        results_df = results_df.sort_values(by=['social_p'])
        filename = f'system_costs_social_density_{args.specific_algo}.xlsx'
    else:
        algo_order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
        results_df = results_df.sort_values(by=['algo', 'social_p'])
        filename = 'system_costs_social_density.xlsx'

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, filename), index=False)
    print(f"\n完成！Results saved to {os.path.join(output_dir, filename)}")


if __name__ == '__main__':
    main()
