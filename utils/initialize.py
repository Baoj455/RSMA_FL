from utils.edge_server import EdgeServer
from utils.multi_cell import init_multi_cell_system, get_device_edge_association_map, compute_channel_gain, compute_spatial_correlation_table
from utils.device import Device
import torch
import numpy as np

def initialize_edge_servers(num_edge_servers, args):
    return [EdgeServer(server_id = i, args = args) for i in range(num_edge_servers)]


def initialize_system(num_devices, num_edge_servers, cell_radius, num_antennas):
    device_position, edge_server_position, distances = init_multi_cell_system(
                                                    num_devices = num_devices,
                                                    num_edge_servers = num_edge_servers,
                                                    area_size = 1000,
                                                    cell_radius = cell_radius)


    association_map = get_device_edge_association_map(device_positions = device_position,
                                                distances = distances,
                                                cell_radius = cell_radius)
    

    association_map = compute_channel_gain(association_map = association_map,
                                            num_antennas = num_antennas)
    
    correlation_tables = compute_spatial_correlation_table(association_map = association_map,
                                                            num_devices = num_devices,
                                                            num_edge_servers = num_edge_servers)


    return association_map, correlation_tables # [{'device_id': 0, 'connected_edge_server_ids': [0], 'distances': [100.0], 'channel_gains': [0.0001]},
                            # {'device_id': 1, 'connected_edge_server_ids': [0], 'distances': [100.0], 'channel_gains': [0.0001]},
                            # ...]
    
def initialize_devices(num_devices, dict_dataset, dataset_train, association_map, model, args):
    devices = []

    for i in range(num_devices):
        # Get dataset for this device
        dataset = [dataset_train[j] for j in dict_dataset[i]]
        
        # Create drop mask for fully connected layers
        drop_mask = []
        for layer in model.parameters():
            if len(layer.shape) == 2:  # Fully connected layer
                drop_mask.append(torch.ones_like(layer))
                
        device = Device(device_id = i, association_map = association_map[i], 
                       data_idxs = dict_dataset[i], dataset = dataset, 
                       drop_rate = 0.0, drop_mask = drop_mask, args = args)
        devices.append(device)

    return devices



