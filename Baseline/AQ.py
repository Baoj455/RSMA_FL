import numpy as np
from utils.device import Device
from utils.edge_server import EdgeServer
from utils.RSMA import system_update
from Algorithm.Phase_3 import Phase_3

def IQ_function(bit_width: int, a=1.0778, b=0.2761, c=0.2759, d=-0.0844) -> float:
    """
    對應論文公式 (14): 估算不同量化位元對模型收斂的影響 (Impact of Quantization)。
    參數 a, b, c, d 採用論文中 CIFAR-10 資料集的預設擬合結果。
    """
    # bit_width 對應公式中的 2^{l(i)}
    exp_b = np.exp(b * bit_width)
    exp_c = np.exp(c * bit_width)
    
    iq = a * ((exp_b - 1) / (exp_c + 1)) + d
    return max(iq, 0.01)  # 確保影響係數為正值

def AQ(edge_servers: list[EdgeServer], devices: list[Device], args):
    """
    LAQ-HC 輕量級自適應量化演算法 (Lightweight Adaptive Quantization)
    目標：為每個已分組的設備，分配最適合的 quantization_bit。
    """
    # 論文設定的候選量化位元寬度 (Candidate quantization levels)
    candidate_bits = [2, 4, 8, 16, 32]
    # 論文中平衡「數據質量」與「頻寬」的最佳超參數
    alpha = 0.54 
    
    # 1. 收集所有已選中設備的數據量與頻寬，用於後續的正規化 (Normalization)
    all_bandwidths = []
    all_data_quantities = []
    selected_devices = []
    
    for edge_server in edge_servers:
        for group in edge_server.group_set:
            for device in group:
                selected_devices.append(device)
                # 頻寬可用 Common Rate + Private Rate 視為有效傳輸速率
                bandwidth = device.cmn_rate + device.pvt_rate
                all_bandwidths.append(bandwidth)
                all_data_quantities.append(device.data_quantity)
                
    if not selected_devices:
        return

    # 計算 Max/Min 用於 Min-Max 正規化
    max_B, min_B = max(all_bandwidths), min(all_bandwidths)
    max_D, min_D = max(all_data_quantities), min(all_data_quantities)
    
    def normalize(val, max_val, min_val):
        if max_val == min_val: return 1.0
        return (val - min_val) / (max_val - min_val) if (max_val - min_val) > 0 else 1.0

    # 2. 遍歷每個設備，找出能最大化 Flag 指標的量化位元
    for device in selected_devices:
        bandwidth = device.cmn_rate + device.pvt_rate
        norm_B = normalize(bandwidth, max_B, min_B)
        norm_D = normalize(device.data_quantity, max_D, min_D)
        
        best_bit = 32
        max_flag = -float('inf')
        
        for bit in candidate_bits:
            # 估算當前量化位元下的設備貢獻質量 q_{i, l} (對應公式 15 簡化版)
            iq_val = IQ_function(bit)
            q_il = norm_D * iq_val

            # 計算優先級指標 Flag (對應論文公式 9)
            # flag_{i,ℓ(i)} = [α·q + (1-α)·B] / ℓ(i)
            # 其中 ℓ(i) = log₂(bit)，即 log-scale 量化等級 (1,2,3,4,5)
            # 除數為 ℓ(i) 而非 bit 本身
            flag = (alpha * q_il + (1 - alpha) * norm_B) / np.log2(bit)
            
            if flag > max_flag:
                max_flag = flag
                best_bit = bit
                
        # 將計算出的最佳量化位元賦予該設備
        device.quantization_bit = best_bit
    system_update(edge_servers, args)
    return True