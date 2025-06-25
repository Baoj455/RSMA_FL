from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights
from utils.RSMA import system_update
import numpy as np


def WRDD(edge_servers: list[EdgeServer], devices: list[Device], args):
    step_range = round(args.max_drop_rate * 10)
    dropout_rate_sets = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    for edge_server in edge_servers:
        for group in edge_server.group_set:
            # Calculate the communication time and computation time for each device as working rate
            working_rate = []
            for device in group:
                communication_time = cal_communication_time(device, args)
                computation_time = cal_computation_time(device)
                device_working_rate = max(communication_time, computation_time)
                working_rate.append(1 / device_working_rate)
            
            # Sort the devices by working rate in descending order
            max_working_rate = max(working_rate)
            min_working_rate = min(working_rate)
            group_dropout_rate = min(dropout_rate_sets, key=lambda num: abs(num - (1 - min_working_rate / max_working_rate)))
            for device in group:
                device.drop_rate = group_dropout_rate
                device.drop_mask = device.different_drop_rate_masks[group_dropout_rate]

    system_update(edge_servers, args)

    return






def cal_communication_time(device: Device, args):
    model_size = args.quantization_bit * cal_number_of_weights(device.drop_mask) / 1e6 # in MB
    
    t_comm = model_size / (device.cmn_rate + device.pvt_rate)

    return t_comm

def cal_computation_time(device: Device):
    t_comp = 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity / device.comp_capability
    return t_comp