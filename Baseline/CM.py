import numpy as np
from utils.edge_server import EdgeServer
from utils.device import Device
from utils.RSMA import system_update  # 🌟 記得 import

def cal_correlation(h1: np.ndarray, h2: np.ndarray) -> float:
    """
    計算兩個通道之間的空間相關性 (Spatial Correlation)。
    值越接近 1 代表通道越相似，越接近 0 代表越正交。
    """
    norm1 = np.linalg.norm(h1)
    norm2 = np.linalg.norm(h2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    # 計算內積的絕對值並除以長度 (Cosine Similarity)
    return np.abs(np.vdot(h1, h2)) / (norm1 * norm2)

def find_best_correlated_candidate(group: list, candidates: list, server_id: int):
    """
    尋找與當前群組內設備「平均相關性最高」的候選設備
    """
    best_candidate = None
    max_score = -1

    for candidate in candidates:
        # 計算該候選人與群組內所有成員的相關性總和
        current_score = sum(cal_correlation(candidate.channel_gain[server_id], member.channel_gain[server_id]) for member in group)
        
        if current_score > max_score:
            max_score = current_score
            best_candidate = candidate
            
    return best_candidate

def CM_grouping(edge_servers: list[EdgeServer], args):
    """
    CM (Correlation-based Method) 分組演算法 [3]。
    基於設備間的通道空間相關性，將高度相關的設備分在同一組，
    最大化 RSMA 消除干擾的優勢。
    """
    for server in edge_servers:
        if not server.devices:
            continue

        # 清空先前的分組
        server.group_set = []
        remaining_devices = server.devices.copy()

        # 當剩下超過 1 個設備時進行分組配對
        while len(remaining_devices) > 1:
            # 步驟 1: 找出相關性最高的一對設備作為「種子」
            max_corr = -1
            best_seed_pair = (remaining_devices[0], remaining_devices[1])

            for i in range(len(remaining_devices)):
                for j in range(i + 1, len(remaining_devices)):
                    dev1 = remaining_devices[i]
                    dev2 = remaining_devices[j]
                    corr = cal_correlation(dev1.channel_gain[server.id], dev2.channel_gain[server.id])
                    
                    if corr > max_corr:
                        max_corr = corr
                        best_seed_pair = (dev1, dev2)

            # 步驟 2: 建立新群組並加入這兩個種子設備
            new_group = list(best_seed_pair)
            remaining_devices.remove(best_seed_pair[0])
            remaining_devices.remove(best_seed_pair[1])

            # 步驟 3: 如果群組還沒滿 (未達 num_antennas)，繼續挑選最相關的設備加入
            while len(new_group) < args.num_antennas and remaining_devices:
                best_device_to_add = find_best_correlated_candidate(new_group, remaining_devices, server.id)
                if best_device_to_add:
                    new_group.append(best_device_to_add)
                    remaining_devices.remove(best_device_to_add)
            
            # 步驟 4: 完成該群組的建置
            server.group_set.append(new_group)
            for device in new_group:
                device.group_idx = len(server.group_set) - 1

        # 處理剩下的孤兒設備 (自成一組)
        if remaining_devices:
            server.group_set.append(list(remaining_devices))
            for device in remaining_devices:
                device.group_idx = len(server.group_set) - 1
    system_update(edge_servers, args)         
    return True