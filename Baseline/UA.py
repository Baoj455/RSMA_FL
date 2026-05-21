'''import numpy as np
from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights
from Algorithm.Phase_3 import Phase_3 # 🌟 必須有它來結算交集
from utils.RSMA import system_update

def cal_raw_working_rate(device: Device, args) -> float:
    full_mask = device.different_drop_rate_masks[0.0]
    full_weights = cal_number_of_weights(full_mask)
    
    model_size_mb = args.quantization_bit * full_weights / 1e6
    comm_rate = device.cmn_rate + device.pvt_rate
    t_comm = model_size_mb / comm_rate if comm_rate > 0 else float('inf')
    
    t_comp = 6 * full_weights * device.data_quantity / device.comp_capability
    
    bottleneck_time = max(t_comm, t_comp)
    return 1.0 / bottleneck_time if bottleneck_time > 0 else 0.0

def UA(edge_servers: list[EdgeServer], devices: list[Device], args):
    step_range = round(args.max_drop_rate * 10)
    dropout_rate_sets = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    
    for edge_server in edge_servers:
        all_devices_in_server = [device for group in edge_server.group_set if group for device in group]
        if not all_devices_in_server: continue
            
        working_rates = {device: cal_raw_working_rate(device, args) for device in all_devices_in_server}
        C_s = max(working_rates.values())
        
        for group in edge_server.group_set:
            if not group: continue
            
            group_d_list = []
            for device in group:
                C_w = working_rates[device]
                P_r_exact = 1.0 - (C_w / C_s) if C_s > 0 else 0.0
                P_r = min(dropout_rate_sets, key=lambda num: abs(num - P_r_exact))
                group_d_list.append(P_r)
                
            final_d = max(group_d_list) if group_d_list else 0.0
            
            reference_mask = group[0].different_drop_rate_masks[final_d]
            
            for device in group:
                device.drop_rate = final_d
                device.drop_mask = reference_mask 
                
    system_update(edge_servers, args)'''

import numpy as np
from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights
from Algorithm.Phase_3 import Phase_3 # 🌟 必須有它來結算交集
from utils.RSMA import system_update

def cal_raw_working_rate(device: Device, args) -> float:
    full_mask = device.different_drop_rate_masks[0.0]
    full_weights = cal_number_of_weights(full_mask)
    
    model_size_mb = args.quantization_bit * full_weights / 1e6
    comm_rate = device.cmn_rate + device.pvt_rate
    t_comm = model_size_mb / comm_rate if comm_rate > 0 else float('inf')
    
    t_comp = 6 * full_weights * device.data_quantity / device.comp_capability
    
    bottleneck_time = max(t_comm, t_comp)
    return 1.0 / bottleneck_time if bottleneck_time > 0 else 0.0

def UA(edge_servers: list[EdgeServer], devices: list[Device], args):
    step_range = round(args.max_drop_rate * 10)
    dropout_rate_sets = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    
    for edge_server in edge_servers:
        all_devices_in_server = [device for group in edge_server.group_set if group for device in group]
        if not all_devices_in_server: continue
            
        working_rates = {device: cal_raw_working_rate(device, args) for device in all_devices_in_server}
        C_s = max(working_rates.values())
        
        for group in edge_server.group_set:
            if not group: continue
            
            group_d_list = []
            for device in group:
                C_w = working_rates[device]
                P_r_exact = 1.0 - (C_w / C_s) if C_s > 0 else 0.0
                P_r = min(dropout_rate_sets, key=lambda num: abs(num - P_r_exact))
                group_d_list.append(P_r)
                
            # 🌟 強制群組對齊：取最大 Dropout 比例
            final_d = max(group_d_list) if group_d_list else 0.0
            
            # 🌟 強制拷貝 Mask：讓特徵 100% 重疊
            reference_mask = group[0].different_drop_rate_masks[final_d]
            
            for device in group:
                device.drop_rate = final_d
                device.drop_mask = reference_mask 
                
    system_update(edge_servers, args)