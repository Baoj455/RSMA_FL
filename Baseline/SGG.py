from utils.edge_server import EdgeServer
from utils.device import Device
import numpy as np
from utils.RSMA import system_update
from math import ceil

def SGG(edge_servers: list[EdgeServer], args):
    # Initialize the group set for each edge server
    for edge_server in edge_servers:
        for device in edge_server.devices.copy():
            edge_server.group_set.append([])
            edge_server.group_set[-1].append(device)
            device.group_idx = len(edge_server.group_set) - 1

    for edge_server in edge_servers:
        # Initialize the device list and power
        device_list = edge_server.devices.copy()
        P0 = args.total_power_budget / ((args.num_antennas + 1) * (ceil(len(edge_server.devices) / args.num_antennas)))
        while len(device_list) > 0:
            # Calculate power for the later SINR calculation
            delta_SINR = []
            for device in device_list:
                delta_k = cal_SINR(device, edge_server, P0, args)
                delta_SINR.append((device, delta_k))

            # Find the maxumum delta_SINR = [(device, (delta_SINR, group_idx))]
            max_delta_SINR = max(delta_SINR, key=lambda x: x[1][0])
            max_delta_SINR_device = max_delta_SINR[0]
            max_delta_SINR_group_idx = max_delta_SINR[1][1]
            # Add the device to the group
            previous_group_idx = max_delta_SINR_device.group_idx
            edge_server.group_set[max_delta_SINR_group_idx].append(max_delta_SINR_device)
            max_delta_SINR_device.group_idx = max_delta_SINR_group_idx
            edge_server.group_set[previous_group_idx].remove(max_delta_SINR_device)
            if len(edge_server.group_set[previous_group_idx]) == 0:
                edge_server.group_set.pop(previous_group_idx)
                for d in edge_server.devices:
                    if d.group_idx > previous_group_idx:
                        d.group_idx -= 1
            
            device_list.remove(max_delta_SINR_device)

    system_update(edge_servers, args)

    return True

def cal_SINR(device: Device, edge_server: EdgeServer, P0: float, args):
    # Calculate the SINR in every group and find the maximum and second maximum SINR with index
    max_SINR = (float("-inf"), None)
    second_SINR = (float("-inf"), None)
    for group_idx, group in enumerate(edge_server.group_set):
        if device in group:
            continue
        # Find the min channel gain and in the group
        min_channel_gain = float(np.linalg.norm(device.channel_gain[edge_server.id]))
        group_size = len(group) + 1
        for d in group:
            if np.linalg.norm(d.channel_gain[edge_server.id]) < min_channel_gain:
                min_channel_gain = np.linalg.norm(d.channel_gain[edge_server.id])
        # Calculate the common rate and private rate
        private_rate = P0 * np.linalg.norm(device.channel_gain[edge_server.id]) ** 2 / (P0 * (group_size - 1) + args.noise_power)
        common_rate = P0 * min_channel_gain ** 2 / (P0 * group_size + args.noise_power)
        if private_rate + common_rate > max_SINR[0]:
            second_SINR = max_SINR
            max_SINR = (private_rate + common_rate, group_idx)
        elif private_rate + common_rate > second_SINR[0]:
            second_SINR = (private_rate + common_rate, group_idx)

    delta_k = ( (max_SINR[0] - second_SINR[0]), max_SINR[1] )
    

    return delta_k

    





