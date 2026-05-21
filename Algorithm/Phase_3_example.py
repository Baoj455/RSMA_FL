from utils.device import Device
from utils.edge_server import EdgeServer
from utils.cost import single_device_cost
from utils.dropout import cal_number_of_weights
import numpy as np


def Phase_3_example(args, edge_servers: list[EdgeServer], devices: list[Device]):
    step_range = round(args.max_drop_rate * 10)
    dropout_rate_sets = [round(i * 0.1, 1) for i in range(0, int(step_range) + 1, 2)]

    for e in edge_servers:
        for g in e.group_set:
            undone_devices = set(g)
            while undone_devices:
                # Select the device k with the highest cost (bw + comp + dropout)
                max_cost = float('-inf')
                selected_device = None
                for d in undone_devices:
                    # Calculate the cost of the device
                    cost = single_device_cost(d, args)
                    if cost > max_cost:
                        max_cost = cost
                        selected_device = d

                # Calculate the DACI of each drop rate in the dropout_rate_sets for the selected device
                daci_list = []
                for drop_rate in dropout_rate_sets:
                    daci = DACI(selected_device, e, g, drop_rate, args)
                    daci_list.append(daci)

                # Select the drop rate with the lowest DACI
                min_daci = min(daci_list)
                selected_drop_rate = dropout_rate_sets[daci_list.index(min_daci)]

                # Update the drop rate of the selected device
                selected_device.drop_rate = selected_drop_rate
                selected_device.drop_mask = selected_device.different_drop_rate_masks[selected_drop_rate]

                # Update the undone_devices
                undone_devices.remove(selected_device)
            

            

def DACI(device: Device, edge_server: EdgeServer, group: list[Device], drop_rate: float, args):
    group_size = len(group)
    cr_sum = 0
    target_mask = device.different_drop_rate_masks[drop_rate]

    for device_i in group:
        CR_i = device_i.cmn_rate / (device_i.cmn_rate + device_i.pvt_rate)
        overlap = {}
        for layer_name, mask in target_mask.items():
            overlap_mask = mask.clone()
            for d in group:
                if layer_name in d.drop_mask:  # Check if layer_name exists in drop_mask
                    overlap_mask = overlap_mask * d.drop_mask[layer_name]
            overlap[layer_name] = overlap_mask
        numerator = cal_number_of_weights(overlap)
        denominator = cal_number_of_weights(device_i.drop_mask)
        cr_sum += np.abs(CR_i - numerator / denominator)
        

    common_part_ratio_cost = cr_sum / group_size


    # Calculate dropout cost for other devices
    dropout_cost = 0

    for device_i in group:
        if device_i != device:
            dropout_cost += (device_i.data_quantity / edge_server.get_total_data_quantity()) * (args.dropout_penalty * (1 / (1 - device_i.drop_rate)))

    
    # Calculate dropout cost for the target device under the new drop rate
    dropout_cost += (device.data_quantity / edge_server.get_total_data_quantity()) * (args.dropout_penalty * (1 / (1 - drop_rate)))
    dropout_cost = dropout_cost / group_size

    # print(f"({common_part_ratio_cost + dropout_cost}, {common_part_ratio_cost}, {dropout_cost}) at drop_rate {drop_rate}")
    return common_part_ratio_cost + dropout_cost

def check_phase_3_example_feasibility(edge_servers: list[EdgeServer]):
    print("\nPhase 3 Feasibility Check:")
    for i, edge_server in enumerate(edge_servers):
        print(f"\nEdge Server {i}:")
        for group in edge_server.group_set:
            print("\nGroup:")
            for device in group:
                print(f"  Device {device.id}: dropout rate = {device.drop_rate}")
