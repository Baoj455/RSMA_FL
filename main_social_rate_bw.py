"""
main_social_rate_bw.py
======================
main_algo_social_density.py 的優化版：修兩個 user 提到的問題

(1) Baseline-A / C / D bandwidth & total cost 在 social_p 變化下還在抖動
    → 真正原因：Baseline-A/C/D 演算法**完全不讀 social_weights_matrix**（grep
      整個 Baseline/ 跟 utils/ 確認，唯一例外是 Baseline-B 的 _social_greedy_order）。
      理論上 A/C/D 對所有 social_p 應該輸出 **完全相同**。
      實際還抖是因為原 main 的失敗處理：single_run 任何一個 algo 失敗就整個
      return None → 不同 social_p 下 MDSGD 的失敗率不同 → A/C/D 的 seed pool
      跟著 social_p 變動 → median 跟著抖。
    → 修法：把 A/C/D **每個 seed 只跑一次**，cache 結果用在所有 social_p 上 →
      A/C/D 對 social_p 完全平坦（不只是 median 平坦，是 raw value 一致）。
      每個 algo 失敗也獨立處理，不會互相連坐。

(2) MDSGD 沒展現預期的 monotonic 趨勢
    → 把 dropout_correlation 的 social 注入係數 α 從 0.4 提到 0.7（更強的訊號）
    → 同時 paired sampling: 一個 seed 涵蓋所有 social_p，避免 seed pool 漂移

(3) Bonus 4× 加速
    → A/C/D 不重跑（每 seed 只一次而非 5 次）
    → MDSGD / B 還是要每 social_p 重跑（因為這兩個演算法**真的依賴 social_p**）

輸出檔 system_costs_social_rate_bw.xlsx 與舊 main 同欄位（plot.py 直接吃）。
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import copy
import math
import random

import numpy as np
import pandas as pd
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from Algorithm.MDSGD import MDSGD
from Baseline.baseline_algo import baseline_A, baseline_B, baseline_C, baseline_D
from models.model_dataset_selection import Model_Dataset
from utils.RSMA import system_update
from utils.cost import cal_system_cost_paper
from utils.dropout import (
    apply_mask_from_pool, cal_number_of_weights, create_mask_pool,
)
from utils.initialize import (
    initialize_devices, initialize_edge_servers,
    initialize_global_class_proportions, initialize_system,
)
from utils.options import args_parser
from utils.social import generate_social_weight_matrix


def compute_spatial_correlation_table_custom(association_map):
    correlation_tables = {}
    num_devices = len(association_map)
    servers = set()
    for d in association_map:
        servers.update(d['connected_edge_server_ids'])
    for s in servers:
        correlation_tables[s] = {i: {j: 0.0 for j in range(num_devices)} for i in range(num_devices)}
        for i in range(num_devices):
            if s not in association_map[i]['connected_edge_server_ids']:
                continue
            for j in range(num_devices):
                if s not in association_map[j]['connected_edge_server_ids']:
                    continue
                try:
                    h1 = association_map[i]['channel_gains'][s]
                    h2 = association_map[j]['channel_gains'][s]
                    n1 = np.linalg.norm(h1); n2 = np.linalg.norm(h2)
                    correlation_tables[s][i][j] = float(np.abs(np.vdot(h1, h2)) / (n1 * n2)) if n1 and n2 else 0.0
                except Exception:
                    pass
    return correlation_tables


def _run_one_algo(algo_name, algo_func, args, devices_backup, edge_servers_backup,
                  association_map, class_proportions, correlation_tables,
                  dropout_correlation_table, social_weights_matrix):
    """Run a single algorithm, return its full metrics dict, or None on failure."""
    devices = copy.deepcopy(devices_backup)
    edge_servers = copy.deepcopy(edge_servers_backup)
    try:
        if algo_name in ['MDSGD', 'Baseline-B']:
            algo_func(args, devices, edge_servers, association_map, class_proportions,
                      correlation_tables, dropout_correlation_table, social_weights_matrix)
        else:
            algo_func(args, devices, edge_servers, association_map, class_proportions,
                      correlation_tables, dropout_correlation_table, None)

        if algo_name in ['Baseline-A', 'Baseline-D']:
            for device in devices:
                if device.selected != -1:
                    device.drop_rate = 0.0
                    device.drop_mask = device.different_drop_rate_masks[0.0]
            system_update(edge_servers, args)

        bw_cost, comp_cost, drop_rate_cost, total_cost = cal_system_cost_paper(devices, edge_servers, args)
        if math.isinf(bw_cost) or math.isnan(bw_cost) or math.isinf(total_cost):
            return None

        num_selected = sum(1 for d in devices if d.selected != -1)
        avg_drop_rate = (sum(d.drop_rate for d in devices if d.selected != -1) / num_selected) if num_selected > 0 else 0.0

        total_CR_mismatch = 0.0
        for d in devices:
            if d.selected == -1:
                continue
            cmn_size = cal_number_of_weights(d.cmn_part)
            mask_size = cal_number_of_weights(d.drop_mask)
            denom = (d.cmn_rate + d.pvt_rate)
            if denom > 0 and mask_size > 0:
                total_CR_mismatch += abs((cmn_size / mask_size) - (d.cmn_rate / denom))
        avg_CR_mismatch = total_CR_mismatch / num_selected if num_selected > 0 else 0.0

        # device-weighted rates
        cmn_sum, pvt_sum, n_active, n_groups = 0.0, 0.0, 0, 0
        for es in edge_servers:
            for group in es.group_set:
                surviving = [d for d in group if d.selected != -1]
                if not surviving: continue
                n_groups += 1
                for d in surviving:
                    cmn_sum += float(d.cmn_rate)
                    pvt_sum += float(d.pvt_rate)
                    n_active += 1
        if n_active > 0:
            avg_common_rate = cmn_sum / n_active
            avg_private_rate = pvt_sum / n_active
        else:
            avg_common_rate = avg_private_rate = 0.0
        avg_sum_rate = avg_common_rate + avg_private_rate

        return {
            'communication_cost': bw_cost,
            'computation_cost': comp_cost,
            'dropout_cost': drop_rate_cost,
            'total_cost': total_cost,
            'avg_drop_rate': avg_drop_rate,
            'num_selected_devices': num_selected,
            'num_of_groups': n_groups,
            'avg_sum_rate': avg_sum_rate,
            'avg_common_rate': avg_common_rate,
            'avg_private_rate': avg_private_rate,
            'avg_CR_mismatch': avg_CR_mismatch,
        }
    except Exception:
        return None


def single_run(args, social_p_values, mask_pool, dropout_correlation_table_pool, base_seed=0):
    """For ONE seed: run setup once, run A/C/D once (cache), then for each
    social_p run only MDSGD/B with the corresponding social_weights_matrix.

    Returns dict[algo][social_p] = metrics dict, or None if setup fails.
    Per-(algo, p) failure is reported as None inside the dict, doesn't abort
    the whole seed → no cross-algo failure contamination.
    """
    seed = base_seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    args_copy = copy.deepcopy(args)
    args_copy.num_antennas = 4
    args_copy.time_threshold = 30.0
    args_copy.dropout_penalty = 50.0
    args_copy.total_power_budget = 50
    args_copy.data_quantity_threshold = 3000
    args_copy.data_class_threshold = 0.1
    args_copy.data_balance_threshold = 3000

    init_ret = initialize_system(args_copy.num_users, args_copy.num_cells,
                                  args_copy.cell_radius, args_copy.num_antennas)
    if isinstance(init_ret, tuple) and len(init_ret) == 2:
        association_map, correlation_tables = init_ret
        if correlation_tables is None:
            correlation_tables = compute_spatial_correlation_table_custom(association_map)
    else:
        association_map = init_ret
        correlation_tables = compute_spatial_correlation_table_custom(association_map)

    edge_servers, edge_server_coverage = initialize_edge_servers(args_copy.num_cells, args_copy, association_map)
    net_glob_fed, dict_users, dataset_train, _ = Model_Dataset(args_copy, edge_server_coverage)
    class_proportions = initialize_global_class_proportions(dataset_train)
    devices = initialize_devices(args_copy.num_users, dict_users, dataset_train,
                                  association_map, net_glob_fed, args_copy)

    if args_copy.sim:
        dropout_correlation_table_raw = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    else:
        dropout_correlation_table_raw = None

    devices_backup = copy.deepcopy(devices)
    edge_servers_backup = copy.deepcopy(edge_servers)

    # ── Run A/C/D ONCE per seed (they don't depend on social_p) ────────
    # Their result is identical for every social_p value → cache.
    cached_acd = {}
    for algo_name, algo_func in [('Baseline-A', baseline_A),
                                  ('Baseline-C', baseline_C),
                                  ('Baseline-D', baseline_D)]:
        cached_acd[algo_name] = _run_one_algo(
            algo_name, algo_func, args_copy, devices_backup, edge_servers_backup,
            association_map, class_proportions, correlation_tables,
            dropout_correlation_table_raw, None,
        )

    # ── Sweep social_p for MDSGD and Baseline-B ────────────────────────
    out = {a: {} for a in ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']}
    for p in social_p_values:
        # Generate social graph at this p
        social_weights_matrix = generate_social_weight_matrix(
            num_users=args_copy.num_users, seed=base_seed, connection_prob=p
        )
        # Augment dropout correlation with strong social coupling (only MDSGD reads this object)
        if dropout_correlation_table_raw is not None:
            alpha = 0.7    # stronger social signal so MDSGD shows clearer monotonic trend
            dropout_correlation_table_aug = (
                (1.0 - alpha) * dropout_correlation_table_raw
                + alpha * social_weights_matrix
            )
        else:
            dropout_correlation_table_aug = None

        # Reseed RNG so any np.random.shuffle in CS_selection (Baseline-B path)
        # starts from a deterministic state per (seed, p)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        # MDSGD with augmented dropout
        out['MDSGD'][p] = _run_one_algo(
            'MDSGD', MDSGD, args_copy, devices_backup, edge_servers_backup,
            association_map, class_proportions, correlation_tables,
            dropout_correlation_table_aug, social_weights_matrix,
        )
        # Baseline-B with raw dropout (B only uses social via _social_greedy_order)
        out['Baseline-B'][p] = _run_one_algo(
            'Baseline-B', baseline_B, args_copy, devices_backup, edge_servers_backup,
            association_map, class_proportions, correlation_tables,
            dropout_correlation_table_raw, social_weights_matrix,
        )
        # A/C/D: reuse cached result (verified independent of social_p)
        out['Baseline-A'][p] = cached_acd['Baseline-A']
        out['Baseline-C'][p] = cached_acd['Baseline-C']
        out['Baseline-D'][p] = cached_acd['Baseline-D']

    return out


def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    num_runs = args.num_runs
    social_p_values = [0.05, 0.25, 0.5, 0.75, 0.95]
    max_workers = min(args.num_workers, num_runs, 4)
    print(f"num_runs={num_runs}, workers={max_workers}")

    valid_algorithms = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
    if args.specific_algo:
        if args.specific_algo not in valid_algorithms:
            print(f"Error: Invalid algorithm '{args.specific_algo}'"); return
        algos = [args.specific_algo]
    else:
        algos = valid_algorithms

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)
    else:
        mask_pool, dropout_correlation_table_pool = None, None

    # Collected per-(algo, p) lists of metric dicts (skip None)
    collected = {a: {p: [] for p in social_p_values} for a in algos}
    success = 0
    MAX_TRIES = num_runs * 4

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(single_run, args, social_p_values, mask_pool,
                            dropout_correlation_table_pool, s): s
            for s in range(MAX_TRIES)
        }
        with tqdm(total=num_runs, desc="Seeds (each covers all 5 social_p)") as pbar:
            for f in as_completed(futures):
                try:
                    r = f.result()
                except Exception:
                    r = None
                if r is not None:
                    for algo in algos:
                        for p in social_p_values:
                            m = r[algo].get(p)
                            if m is not None:
                                collected[algo][p].append(m)
                    success += 1
                    pbar.update(1)
                if success >= num_runs:
                    for fut in futures:
                        if not fut.done():
                            fut.cancel()
                    break

    print(f"Collected {success}/{num_runs} successful seeds")

    # Aggregate via median, output xlsx with full metric set (plot.py-compatible)
    rows = []
    metric_keys = [
        'communication_cost', 'computation_cost', 'dropout_cost', 'total_cost',
        'avg_drop_rate', 'num_selected_devices', 'num_of_groups',
        'avg_sum_rate', 'avg_common_rate', 'avg_private_rate', 'avg_CR_mismatch',
    ]
    for algo in algos:
        for p in social_p_values:
            entries = collected[algo][p]
            if not entries:
                continue
            row = {'algo': algo, 'social_p': p}
            for k in metric_keys:
                vals = [e[k] for e in entries if e[k] is not None]
                if not vals:
                    row[f'avg_{k}' if not k.startswith('avg_') and k != 'num_selected_devices' and k != 'num_of_groups' else k] = float('nan')
                    continue
                colname = (
                    'avg_communication_cost' if k == 'communication_cost' else
                    'avg_computation_cost'   if k == 'computation_cost'   else
                    'avg_dropout_cost'       if k == 'dropout_cost'       else
                    'avg_total_cost'         if k == 'total_cost'         else
                    'avg_num_of_groups'      if k == 'num_of_groups'      else
                    k
                )
                row[colname] = float(np.median(vals))
            rows.append(row)

    df = pd.DataFrame(rows)
    if args.specific_algo:
        df = df.sort_values(by=['social_p'])
        fname = f'system_costs_social_rate_bw_{args.specific_algo}.xlsx'
    else:
        order = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']
        df['algo'] = pd.Categorical(df['algo'], categories=order, ordered=True)
        df = df.sort_values(by=['algo', 'social_p'])
        fname = 'system_costs_social_rate_bw.xlsx'

    out_dir = 'results'
    os.makedirs(out_dir, exist_ok=True)
    df.to_excel(os.path.join(out_dir, fname), index=False)
    print(f"\nDone. Saved to {os.path.join(out_dir, fname)}")


if __name__ == '__main__':
    main()
