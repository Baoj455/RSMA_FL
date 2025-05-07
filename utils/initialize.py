from edge_server import EdgeServer
from multi_cell import init_multi_cell_system, get_device_edge_coverage_map
from device import Device
import torch

def initialize_edge_servers(num_edge_servers):
    return [EdgeServer(server_id = i) for i in range(num_edge_servers)]


def initialize_system(num_devices, num_edge_servers, cell_radius):
    device_position, edge_server_position, distances = init_multi_cell_system(
                                                    num_devices = num_devices,
                                                    num_edge_servers = num_edge_servers,
                                                    area_size = 1000,
                                                    cell_radius = cell_radius)


    association_map = get_device_edge_coverage_map(device_positions = device_position,
                                                distances = distances,
                                                cell_radius = cell_radius)
    
    return association_map # [{"device_id": dev_id, "connected_edge_server_ids": connected_edges, "distances": connected_distances},
                            # {"device_id": dev_id, "connected_edge_server_ids": connected_edges, "distances": connected_distances},
                            # ...]

def initialize_devices(num_devices, dict_dataset, dataset_train, association_map, model):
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
                       drop_rate = 0.0, drop_mask = drop_mask)
        devices.append(device)

    return devices



