
import numpy as np
from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights
from Algorithm.Phase_3 import Phase_3 # 🌟 必須有它來結算交集
from utils.RSMA import system_update 

def cal_latency(device: Device, d: float, q: int) -> float:
    mask = device.different_drop_rate_masks[d]
    weights = cal_number_of_weights(mask)
    t_comp = 6 * weights * device.data_quantity / device.comp_capability
    
    rate = device.cmn_rate + device.pvt_rate
    t_comm = (q * weights / 1e6) / rate if rate > 0 else float('inf')
    
    return t_comp + t_comm

def CD(edge_servers: list[EdgeServer], devices: list[Device], args):
    step_range = round(args.max_drop_rate * 10)
    dropout_candidates = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    quantization_candidates = [2, 4, 8, 16, 32]
    
    T_target = args.time_threshold 

    for edge_server in edge_servers:
        for group in edge_server.group_set:
            if not group: continue
            
            group_best_d = []
            group_best_q = []
            
            for device in group:
                best_d, best_q = dropout_candidates[-1], quantization_candidates[0]
                min_cost = float('inf')
                for d in dropout_candidates:
                    for q in quantization_candidates:
                        latency = cal_latency(device, d, q)
                        latency_penalty = max(0, (latency - T_target) / T_target)
                        norm_q = q / 32.0 
                        loss_penalty = (d / (1.01 - d)) + ((1 - d) / (norm_q ** 2))
                        cost = 10.0 * latency_penalty + loss_penalty
                        if cost < min_cost:
                            min_cost = cost
                            best_d, best_q = d, q
                group_best_d.append(best_d)
                group_best_q.append(best_q)
                
            # 🌟 強制群組對齊：取最大 Dropout 比例
            final_d = max(group_best_d) if group_best_d else 0.0
            final_q = min(group_best_q) if group_best_q else 32
            
            # 🌟 強制拷貝 Mask：讓特徵 100% 重疊
            reference_mask = group[0].different_drop_rate_masks[final_d]
            
            for device in group:
                device.drop_rate = final_d
                device.quantization_bit = final_q
                device.drop_mask = reference_mask 
                
    system_update(edge_servers, args)