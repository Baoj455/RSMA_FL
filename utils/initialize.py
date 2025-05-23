from utils.edge_server import EdgeServer
from utils.multi_cell import init_multi_cell_system, get_device_edge_association_map, compute_channel_gain, compute_spatial_correlation_table
from utils.device import Device
import torch
import numpy as np

def initialize_edge_servers(num_edge_servers, args, association_map):
    # Create a dictionary to store devices under each edge server's coverage
    edge_server_coverage = {}
    for i in range(args.num_cells):
        edge_server_coverage[i] = []
        for j in range(len(association_map)):
            if i in association_map[j]['connected_edge_server_ids']:
                edge_server_coverage[i].append(association_map[j]['device_id'])

    return [EdgeServer(server_id = i, args = args, coverage = edge_server_coverage[i]) for i in range(num_edge_servers)], edge_server_coverage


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



# # Check if each edge server can meet data class distribution constraints with available devices
# print("\nChecking data class distribution feasibility for each edge server:")
# for i, edge_server in enumerate(edge_servers):
#     print(f"\nEdge Server {i}:")
    
#     # Get all connectable devices that haven't been selected yet
#     available_devices = [device for device in devices if device.selected == -1 and i in device.connected_edge_server_ids]
#     print(f"Available device IDs: {[device.id for device in available_devices]}")
    
#     if not available_devices:
#         print("No available devices to connect!")
#         continue
    
#     # Add all available devices to the edge server
#     for device in available_devices:
#         edge_server.add_device(device)
#         device.selected = i
    
#     # Calculate total data and class distribution after adding devices
#     total_data = edge_server.get_total_data_quantity()
#     data_dist = edge_server.get_data_class_list(args)
    
#     print("\nClass Distribution after adding devices:")
#     for class_idx, (count, target) in enumerate(zip(data_dist, class_proportions)):
#         proportion = count / total_data if total_data > 0 else 0
#         print(f"Class {class_idx}: {count} samples ({proportion:.2%})")
        
#         if abs(proportion - target) > args.data_class_threshold:
#             print(f"  ⚠️ Warning: Class {class_idx} proportion ({proportion:.2%}) is over threshold ({args.data_class_threshold:.2%})")

# # Check if total data across all devices equals dataset size
# def verify_data_distribution(devices, dataset_train):
#     total_device_data = sum(device.data_quantity for device in devices)
#     total_dataset_size = len(dataset_train)

#     print(f"\nVerifying total data distribution:")
#     print(f"Total data points across all devices: {total_device_data}")
#     print(f"Total dataset size: {total_dataset_size}")

#     if total_device_data != total_dataset_size:
#         print(f"⚠️ Warning: Data distribution mismatch!")
#         print(f"  {total_dataset_size - total_device_data} data points are unaccounted for")
#     else:
#         print("✓ All dataset points are properly distributed across devices")

#     # Verify no data point is assigned to multiple devices
#     all_data_points = []
#     for device in devices:
#         all_data_points.extend(device.data_idxs)
        
#     unique_data_points = set(all_data_points)
#     if len(all_data_points) != len(unique_data_points):
#         print("\n⚠️ Warning: Some data points are assigned to multiple devices!")
#         print(f"  Total assignments: {len(all_data_points)}")
#         print(f"  Unique assignments: {len(unique_data_points)}")
#         print(devices[0].data_class_list)
#     else:
#         print("\n✓ Each data point is assigned to exactly one device")

