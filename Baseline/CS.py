import numpy as np
from collections import defaultdict
from utils.device import Device
from utils.edge_server import EdgeServer

def _social_greedy_order(group_devices, social_weights_matrix):
    """Greedy ordering: socially connected devices are placed adjacent,
    so that sequential assignment groups them onto the same edge server."""
    if len(group_devices) <= 1:
        return group_devices

    remaining = list(group_devices)
    ordered = []

    # Seed: pick the device with highest total social weight to all others
    seed = max(remaining, key=lambda d: sum(
        social_weights_matrix[d.id][o.id] for o in remaining if o != d
    ))
    ordered.append(seed)
    remaining.remove(seed)

    while remaining:
        last = ordered[-1]
        next_dev = max(remaining, key=lambda d: social_weights_matrix[d.id][last.id])
        ordered.append(next_dev)
        remaining.remove(next_dev)

    return ordered


def CS_selection(devices: list[Device], edge_servers: list[EdgeServer], args, social_weights_matrix=None):
    """
    CS (Coverage-aware Selection) 挑選與分配演算法。
    對應論文中的 Algorithm 1: Equal Assignment。
    目標：在考量網路拓撲限制(通訊範圍)的前提下，將設備平均分配給邊緣伺服器，
    以最小化各邊緣伺服器之間的資料分佈差異 (Non-IID 緩解)。
    """
    # 1. 特徵分組 (Grouping based on Statistical Properties and Network Topology)
    # 建立字典來分組，鍵值為: (主要數據類別, 可連線的邊緣伺服器 ID 集合)
    groups = defaultdict(list)
    
    for device in devices:
        # 找出該設備數量最多的資料類別，代表其分佈特徵
        dominant_class = int(np.argmax(device.data_class_list))
        # 取得該設備在覆蓋範圍內的邊緣伺服器 (排序以確保 tuple 鍵值一致)
        conn_tuple = tuple(sorted(device.connected_edge_server_ids))
        
        # 若該設備沒有被任何伺服器覆蓋，則直接淘汰不參與訓練
        if not conn_tuple:
            device.selected = -1
            continue
            
        group_key = (dominant_class, conn_tuple)
        groups[group_key].append(device)
        
    # 2. 覆蓋感知平均分配 (Algorithm 1: Equal Assignment)
    for group_key, group_devices in groups.items():
        G_o = len(group_devices)           # 該組的設備總數
        available_edges = list(group_key[1]) 
        rho = len(available_edges)         # 該組可連線的伺服器數量
        
        if rho == 0:
            continue
            
        # 排序設備：有 social graph 時按社交親和度排列，否則隨機打亂
        if social_weights_matrix is not None:
            group_devices = _social_greedy_order(group_devices, social_weights_matrix)
        else:
            np.random.shuffle(group_devices)
        
        # 計算每個伺服器應該分到幾個設備 (對應論文 Algorithm 1 的條件判斷)
        base_assign = G_o // rho  # 基本配額
        remainder = G_o % rho     # 餘數配額
        
        device_idx = 0
        for i, edge_id in enumerate(available_edges):
            # 前 remainder 個伺服器多分 1 個設備，完美涵蓋論文中 >rho, <rho 與 =rho 的邏輯
            assign_count = base_assign + (1 if i < remainder else 0)
            
            # 執行指派
            for _ in range(assign_count):
                if device_idx < G_o:
                    device = group_devices[device_idx]
                    
                    # 更新設備狀態
                    device.selected = 1
                    device.edge_server_id = edge_id
                    
                    # 將設備加入到對應的邊緣伺服器中
                    edge_servers[edge_id].devices.append(device)
                    device_idx += 1

    return True
