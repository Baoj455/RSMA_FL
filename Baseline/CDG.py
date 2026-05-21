import numpy as np
from utils.edge_server import EdgeServer
from utils.device import Device
from utils.RSMA import system_update

def cal_channel_similarity(h1: np.ndarray, h2: np.ndarray, s1_nor: float, s2_nor: float, beta: float = 0.5) -> float:
    """
    計算兩設備間的通道相似度指標 D_ij (Yang et al., TCCN 2025, Algorithm 1)。
    D_ij = β * M_ij + (1-β) * min(s_i_nor, s_j_nor)
    其中 M_ij 為歸一化內積 (Cosine Similarity)，s_nor 為歸一化通道強度。
    D_ij 值越大代表兩設備越適合分在同一 RSMA 群組。
    """
    norm1 = np.linalg.norm(h1)
    norm2 = np.linalg.norm(h2)
    if norm1 == 0 or norm2 == 0:
        M_ij = 0.0
    else:
        M_ij = float(np.abs(np.vdot(h1, h2)) / (norm1 * norm2))
    D_ij = beta * M_ij + (1 - beta) * min(s1_nor, s2_nor)
    return D_ij

def find_most_similar_candidate(group: list, candidates: list, server_id: int, norm_strengths: dict, beta: float = 0.5):
    """
    尋找與當前群組內設備「平均相似度最高」的候選設備
    (對應 Yang et al. Algorithm 1: select device maximizing average D_ij with group members)
    """
    best_candidate = None
    max_sim_score = -1

    for candidate in candidates:
        h_c = candidate.channel_gain[server_id]
        s_c_nor = norm_strengths.get(id(candidate), 0.0)
        current_score = sum(
            cal_channel_similarity(h_c, member.channel_gain[server_id], s_c_nor, norm_strengths.get(id(member), 0.0), beta)
            for member in group
        )
        if current_score > max_sim_score:
            max_sim_score = current_score
            best_candidate = candidate

    return best_candidate

def CDG_grouping(edge_servers: list[EdgeServer], args, beta: float = 0.5):
    """
    CDG (Channel-difference-based Grouping) 分組演算法。
    依據 Yang et al. (TCCN 2025) Algorithm 1：
    將通道相似度指標 D_ij 最高的設備分在同一 RSMA 群組，
    使群組共用通道特性，有助於提升 common stream 解碼品質。
    """
    for server in edge_servers:
        if not server.devices:
            continue

        server.group_set = []
        remaining_devices = server.devices.copy()

        # 計算該 server 下所有設備的歸一化通道強度
        strengths = {id(d): np.linalg.norm(d.channel_gain[server.id]) for d in remaining_devices}
        max_s = max(strengths.values()) if strengths else 1.0
        min_s = min(strengths.values()) if strengths else 0.0
        denom = max_s - min_s if (max_s - min_s) > 0 else 1.0
        norm_strengths = {k: (v - min_s) / denom for k, v in strengths.items()}

        while len(remaining_devices) > 1:
            # 1. 找出 D_ij 最大的一對設備作為「種子」
            max_sim = -1
            best_seed_pair = (remaining_devices[0], remaining_devices[1])

            for i in range(len(remaining_devices)):
                for j in range(i + 1, len(remaining_devices)):
                    dev1 = remaining_devices[i]
                    dev2 = remaining_devices[j]
                    sim = cal_channel_similarity(
                        dev1.channel_gain[server.id], dev2.channel_gain[server.id],
                        norm_strengths.get(id(dev1), 0.0), norm_strengths.get(id(dev2), 0.0),
                        beta
                    )
                    if sim > max_sim:
                        max_sim = sim
                        best_seed_pair = (dev1, dev2)

            new_group = list(best_seed_pair)
            remaining_devices.remove(best_seed_pair[0])
            remaining_devices.remove(best_seed_pair[1])

            # 2. 持續加入與群組相似度最高的設備，直到群組滿員
            while len(new_group) < args.num_antennas and remaining_devices:
                best_device = find_most_similar_candidate(new_group, remaining_devices, server.id, norm_strengths, beta)
                if best_device:
                    new_group.append(best_device)
                    remaining_devices.remove(best_device)

            server.group_set.append(new_group)
            for device in new_group:
                device.group_idx = len(server.group_set) - 1

        if remaining_devices:
            server.group_set.append(list(remaining_devices))
            for device in remaining_devices:
                device.group_idx = len(server.group_set) - 1

    system_update(edge_servers, args)
    return True
