from utils.edge_server import EdgeServer
#from utils.multi_cell import init_multi_cell_system, get_device_edge_association_map, compute_channel_gain, compute_spatial_correlation_table
from utils.multi_cell import init_multi_cell_system, get_device_edge_association_map, compute_channel_gain
from utils.device import Device
import torch
import numpy as np

def initialize_edge_servers(num_edge_servers, args, association_map):
    # Create a dictionary to store devices under each edge server's coverage
    total_servers = num_edge_servers if num_edge_servers is not None else getattr(args, 'num_cells', 0)
    if total_servers <= 0:
        connected = [info['connected_edge_server_ids'] for info in association_map]
        flat = [edge_id for ids in connected for edge_id in ids]
        total_servers = (max(flat) + 1) if flat else 0

    edge_server_coverage = {}
    for i in range(total_servers):
        edge_server_coverage[i] = []
        for j in range(len(association_map)):
            if i in association_map[j]['connected_edge_server_ids']:
                edge_server_coverage[i].append(association_map[j]['device_id'])

    return [EdgeServer(server_id = i, args = args, coverage = edge_server_coverage.get(i, [])) for i in range(total_servers)], edge_server_coverage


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

    return association_map # [{'device_id': 0, 'connected_edge_server_ids': [0], 'distances': [100.0], 'channel_gains': [0.0001]},
                            # {'device_id': 1, 'connected_edge_server_ids': [0], 'distances': [100.0], 'channel_gains': [0.0001]},
                            # ...]
    
def initialize_devices(num_devices, dict_dataset, dataset_train, association_map, model, args):
    devices = []

    for i in range(num_devices):
        # Get dataset for this device
        dataset = [dataset_train[j] for j in dict_dataset[i]]
        
        # Create drop mask for fully connected layers
        drop_mask = {}
        for name, layer in model.named_parameters():
            if 'fc' in name and 'weight' in name:  # Fully connected layer weights
                drop_mask[name] = torch.ones_like(layer)
                
        device = Device(device_id = i, association_map = association_map[i], 
                       data_idxs = dict_dataset[i], dataset = dataset, 
                       drop_mask = drop_mask, model = model, args = args)
        devices.append(device)

    return devices

def initialize_global_class_proportions(dataset_train):
    # Calculate class distribution in the training dataset
    total_samples = len(dataset_train)
    class_counts = torch.zeros(len(dataset_train.classes))  # Get number of classes from dataset
    for _, label in dataset_train:
        class_counts[label] += 1
    class_proportions = class_counts / total_samples

    return class_proportions
