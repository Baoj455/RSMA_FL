from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights

def device_bw_cost(device: Device, args):
    # Calculate communication costs for common and private weights
    cmn_weights = args.quantization_bit * cal_number_of_weights(device.cmn_part) / 1e6 # in MB
    pvt_weights = args.quantization_bit * cal_number_of_weights(device.pvt_part) / 1e6 # in MB
    
    # Handle edge cases with zero rates
    if device.cmn_rate == 0 and device.pvt_rate == 0:
        raise ValueError("Both common and private rates cannot be zero")
    elif device.cmn_rate == 0:
        t_comm = pvt_weights / device.pvt_rate
    elif device.pvt_rate == 0:
        t_comm = cmn_weights / device.cmn_rate
    else:
        # Communication time is bottlenecked by the slower transmission
        t_comm = max(cmn_weights / device.cmn_rate, pvt_weights / device.pvt_rate)
        
    # Calculate computation time
    t_comp = 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity / device.comp_capability
    
    # Check if computation time exceeds threshold
    if t_comp >= args.time_threshold:
        raise ValueError("Computation time exceeds threshold")
        
    # Calculate bandwidth cost
    device_bw_cost = t_comm / (args.time_threshold - t_comp)
    return device_bw_cost # in MHz

def cal_group_bw_cost(group: list[Device], args):
    # Initialize with -inf since we want to find maximum
    max_bw_cost = float('-inf')
    
    # Calculate bandwidth cost for each device and find maximum
    for device in group:
        device_cost = device_bw_cost(device, args)
        max_bw_cost = max(max_bw_cost, device_cost)
        
    return max_bw_cost # in MHz

def cal_device_comp_cost(device: Device):
    return 1e-12 * 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity #(in TFlOPs)

def single_device_cost(device: Device, args):
    # should be same as w_comm * group_bw_cost + w_comp * group_comp_cost + w_drop_rate
    return device_bw_cost(device, args) + cal_device_comp_cost(device)


def cal_system_cost(devices: list[Device], edge_servers: list[EdgeServer], args):
    system_cost = 0
    communication_cost = 0
    computation_cost = 0
    drop_rate_cost = 0

    # Calculate communication cost
    for edge_server in edge_servers:
        for group in edge_server.group_set:
            communication_cost += cal_group_bw_cost(group, args)
    
    # Calculate computation cost
    for device in devices:
        if device.selected != -1:
            computation_cost += cal_device_comp_cost(device)

    # Calculate drop rate cost
    for edge_server in edge_servers:
        # Calculate total data quantity of the edge server
        total_data_quantity = edge_server.get_total_data_quantity()
        for device in edge_server.devices:
            drop_rate_cost += (device.data_quantity / total_data_quantity) * (args.dropout_penalty * (1 / (1 - device.drop_rate)))

    system_cost = communication_cost + computation_cost + drop_rate_cost
    return communication_cost, computation_cost, drop_rate_cost, system_cost

def cal_group_comp_cost(group: list[Device]):
    group_comp_cost = 0
    for device in group:
        group_comp_cost += cal_device_comp_cost(device)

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
    
    # print(f"\nDetailed cost breakdown for group:")
    # print(f"Bandwidth cost: {group_bw_cost}")
    # print(f"Computation cost: {1e-12 * group_comp_cost}")
    # print(f"Drop rate cost: {group_drop_rate_cost}")
    # print(f"Total cost: {group_bw_cost + 1e-12 * group_comp_cost + group_drop_rate_cost}")
    
    # return w_comm * group_bw_cost + w_comp * group_comp_cost + w_drop_rate * group_drop_rate_cost
    return group_bw_cost + group_comp_cost + group_drop_rate_cost


