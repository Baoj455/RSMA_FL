from utils.device import Device
from utils.dropout import cal_number_of_weights

def device_bw_cost(device: Device, args):
    t_comm = max(( args.quantization_bit * cal_number_of_weights(device.cmn_part) / device.cmn_rate, args.quantization_bit * cal_number_of_weights(device.pvt_part) / device.pvt_rate))
    t_comp = 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity / device.comp_capability
    device_bw_cost = t_comm / (args.time_threshold - t_comp)
    return device_bw_cost

def cal_group_bw_cost(group: list[Device], args):
    # Initialize with -inf since we want to find maximum
    max_bw_cost = float('-inf')
    
    # Calculate bandwidth cost for each device and find maximum
    for device in group:
        device_cost = device_bw_cost(device, args)
        max_bw_cost = max(max_bw_cost, device_cost)
        
    return max_bw_cost

def cal_group_comp_cost(group: list[Device]):
    group_comp_cost = 0
    for device in group:
        group_comp_cost += 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity

    return group_comp_cost

def cal_group_drop_rate_cost(group: list[Device]):
    group_drop_rate_cost = 0
    for device in group:
        group_drop_rate_cost += 1 / (1 - device.drop_rate)

    return group_drop_rate_cost

def cal_group_cost(group: list[Device], args):
    group_bw_cost = cal_group_bw_cost(group, args)
    group_comp_cost = cal_group_comp_cost(group)
    group_drop_rate_cost = cal_group_drop_rate_cost(group)
    return group_bw_cost + group_comp_cost + group_drop_rate_cost


