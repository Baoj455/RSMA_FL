from utils.edge_server import EdgeServer
from utils.device import Device
import numpy as np
from utils.RSMA import system_update


def Phase_2(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[np.ndarray], dropout_correlation_table: np.ndarray, social_weights_matrix: np.ndarray):
    """GCDG（論文 Phase 2）：用 compatibility graph 形成 RSMA 群組。

    論文公式 (1)：w(k,l) = σ_kl × (1-ρ_kl) × min(|h_k|²,|h_l|²)/max(|h_k|²,|h_l|²)
    程式碼以 SDCI = 1 - w 形式呈現（最小化 = 最大化 w），加強版多保留 dropout overlap 項：
        SDCI = (1-dropout_overlap) × (1-spatial_corr) × (1-social) × (1-channel_balance)
    """
    for edge_server in edge_servers:
        # Mark all devices as ungrouped
        for device in edge_server.devices:
            device.group_idx = -1
        ungrouped = set(edge_server.devices)
        edge_server.group_set = []

        while ungrouped:
            # Step 1: Find the ungrouped device with minimal SDCI to all other ungrouped devices
            min_sdci = float('inf')
            selected_device = None
            for device in ungrouped:
                device_set = [d for d in ungrouped if d != device]
                if not device_set:
                    sdci = 0
                else:
                    sdci = SDCI(args, device, device_set, edge_server, dropout_correlation_table, correlation_tables, social_weights_matrix)
                if sdci < min_sdci:
                    min_sdci = sdci
                    selected_device = device

            # Step 2: Start a new group with this device
            group = [selected_device]
            selected_device.group_idx = len(edge_server.group_set)
            ungrouped.remove(selected_device)

            # Step 3: Add more devices to the group until num_antennas
            while len(group) < args.num_antennas and ungrouped:
                min_sdci = float('inf')
                next_device = None
                for device in ungrouped:
                    sdci = SDCI(args, device, group, edge_server, dropout_correlation_table, correlation_tables, social_weights_matrix)
                    if sdci < min_sdci:
                        min_sdci = sdci
                        next_device = device
                if next_device is not None:
                    group.append(next_device)
                    next_device.group_idx = len(edge_server.group_set)
                    ungrouped.remove(next_device)
                else:
                    break

            edge_server.group_set.append(group)

    # Update transmission rate and group parameters
    system_update(edge_servers, args)


def SDCI(args, device: Device, device_set: list[Device], edge_server: EdgeServer,
         dropout_correlation_table: np.ndarray, correlation_tables: list[np.ndarray],
         social_weights_matrix: np.ndarray):
    """SDCI：四項加權和（數值越小 → 越適合同 group）。

    舊版 4 項相乘 → social/dropout 把 channel 影響稀釋了，導致 MDSGD common rate
    比純 channel-grouping 的 baseline 還低。

    現改成加權和，channel 項主導（70%），social/dropout 為輔助（30%）：
      0.45 × (1 - spatial_corr)     ── channel 方向對齊（最關鍵）
      0.25 × (1 - channel_balance)  ── 避免最弱通道拖累 common rate
      0.15 × (1 - social_weight)    ── social-aware 加分
      0.15 × (1 - dropout_overlap)  ── coordinated dropout 加分
    """
    if not device_set:
        return 0

    es_id = edge_server.id
    h_self_sq = float(np.linalg.norm(device.channel_gain[es_id]) ** 2)

    sdci_sum = 0.0
    for d in device_set:
        dropout_term = 1.0 - float(dropout_correlation_table[device.id, d.id])
        corr_term = 1.0 - float(correlation_tables[es_id][device.id][d.id])
        social_term = 1.0 - float(social_weights_matrix[device.id, d.id])
        h_other_sq = float(np.linalg.norm(d.channel_gain[es_id]) ** 2)
        h_max = max(h_self_sq, h_other_sq)
        balance = (min(h_self_sq, h_other_sq) / h_max) if h_max > 1e-12 else 0.0
        balance_term = 1.0 - balance

        sdci_sum += (0.45 * corr_term
                     + 0.25 * balance_term
                     + 0.15 * social_term
                     + 0.15 * dropout_term)

    return sdci_sum / len(device_set)


def check_phase_2_feasibility(args, edge_servers: list[EdgeServer], correlation_tables: list[np.ndarray]):
    for edge_server in edge_servers:
        print(f"\nEdge Server {edge_server.id} group set:")
        for i, group in enumerate(edge_server.group_set):
            print(f"Group {i}: {[device.id for device in group]}")
            
            # Calculate average spatial correlation within group
            total_correlation = 0
            num_pairs = 0
            for d1_idx, d1 in enumerate(group):
                for d2 in group[d1_idx+1:]:
                    total_correlation += correlation_tables[edge_server.id][d1.id][d2.id]
                    num_pairs += 1
            
            if num_pairs > 0:
                avg_correlation = total_correlation / num_pairs
                print(f"Average spatial correlation in Group {i}: {avg_correlation:.4f}")
            
            if len(group) > args.max_group_size:
                print(f"WARNING: Group {i} exceeds max_group_size of {args.max_group_size}")
            









