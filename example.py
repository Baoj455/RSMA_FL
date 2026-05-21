import os
import math
import copy
import torch
import random
import traceback
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

from utils.options import args_parser
from utils.initialize import (
    initialize_edge_servers,
    initialize_system,
    initialize_devices,
    initialize_global_class_proportions,
)
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import (
    create_mask_pool,
    apply_mask_from_pool,
    cal_number_of_weights,
)
from utils.cost import cal_system_cost
from Algorithm.Phase_1_example import (
    Phase_1_example,
    check_phase_1_example_feasibility,
)
from Algorithm.Phase_2_example import (
    Phase_2_example,
    check_phase_2_example_feasibility,
)
from Algorithm.Phase_3_example import (
    Phase_3_example,
    check_phase_3_example_feasibility,
)

# Run for command line: python example.py --num_users 8 --num_cells 2 --num_antennas 2 --num_classes 5 --data_class_threshold 0.1 --data_quantity_threshold 5 --data_balance_threshold 2
"""
run simple example for the thesis
--num_users 8
--num_cells 2
--num_antennas 2
--num_classes 5
--data_class_threshold 0.19
--data_quantity_threshold 5
--data_balance_threshold 10
"""



def generate_association_map(args):
    association_map = []
    for device_id in range(args.num_users):
        if device_id in [0, 1]:
            connected = [0, 1]
        elif 2 <= device_id <= 3:
            connected = [0]
        else:
            connected = [1]
        # generate channel gain abs
        channel_gain_abs = {}
        for e_id in connected:
            # each channel gain is a MISO channel with 2 antennas (2,)
            channel_gain_abs[e_id] = random.randint(1, 10) / 10

        # generate channel gain
        channel_gains = {}
        for e_id in connected:
            distance = random.randint(10, 300) # meters
            path_loss_exponent = 2.5
            path_loss = 10 ** ((50 + 10 * path_loss_exponent * math.log10(distance)) / 10)
            shadowing = 10 ** (np.random.normal(0, 1) / 10)
            loss = np.sqrt(path_loss * shadowing)
            g_i = np.random.normal(0, 1, args.num_antennas) + 1j * np.random.normal(0, 1, args.num_antennas)  # Small-scale fading
            h_i = g_i / loss
            channel_gains[e_id] = h_i

        association_map.append({
            'device_id': device_id,
            'connected_edge_server_ids': connected,
            'channel_gain_abs': channel_gain_abs,
            'channel_gains': channel_gains
        })
    print(f"Association Map: {association_map}")
    return association_map

def construct_spatial_correlation_table(args, association_map):
    spatial_correlation_table = {}
    for edge_server_id in range(args.num_cells):
        # Get device ids associated with the current edge_server_id
        device_ids = []
        for assoc in association_map:
            if edge_server_id in assoc['connected_edge_server_ids']:
                device_ids.append(assoc['device_id'])
        spatial_correlation_table[edge_server_id] = np.zeros((args.num_users, args.num_users))
        for i in device_ids:
            for j in device_ids:
                if i == j:
                    spatial_correlation_table[edge_server_id][i][j] = 1
                elif i < j:
                    val = random.randint(1, 9) / 10
                    spatial_correlation_table[edge_server_id][i][j] = val
                    spatial_correlation_table[edge_server_id][j][i] = val
    print(f"Spatial Correlation Table: \n{spatial_correlation_table}")
    return spatial_correlation_table

def construct_dropout_correlation_table(args):
    dropout_correlation_table = np.zeros((args.num_users, args.num_users))
    for i in range(args.num_users):
        for j in range(args.num_users):
            if i == j:
                dropout_correlation_table[i][j] = 1
            elif i < j:
                val = random.randint(1, 9) / 10
                dropout_correlation_table[i][j] = val
                dropout_correlation_table[j][i] = val
    print(f"Dropout Correlation Table: \n{dropout_correlation_table}")
    return dropout_correlation_table

def construct_dummy_data(args, data_class_list):
    # Dummy dict_users: mapping user id to list of data indices
    dict_users = {i: list(range(i * 10, (i + 1) * 10)) for i in range(args.num_users)}
    # Dummy dataset_train: list of (data, label) tuples, and a .classes attribute
    class DummyDataset(list):
        def __init__(self, num_samples, num_classes):
            super().__init__([(np.random.randn(3, 32, 32), np.random.randint(0, num_classes)) for _ in range(num_samples)])
            self.classes = list(range(num_classes))
    dataset_train = DummyDataset(args.num_users * 10, 5)  # 5 classes, adjust as needed

    # Dummy net_glob_fed: a minimal model with named_parameters
    class DummyModel:
        def named_parameters(self):
            # Simulate a fully connected layer weight
            return [('fc1.weight', torch.randn(1, 10))]
    net_glob_fed = DummyModel()

    return dict_users, dataset_train, net_glob_fed

def main():
    args = args_parser()
    DEBUG_MODE = args.debug
    
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    
    # Set same seed
    seed = 3  # You can adjust the seed based on run id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # initialize the system
    association_map = generate_association_map(args)
    # Construct the data classes to users
    data_class_list = {
        0: [1, 0, 0, 0, 1],
        1: [1, 0, 0, 1, 0],
        2: [0, 1, 0, 0, 1],
        3: [0, 1, 1, 1, 1],
        4: [1, 0, 1, 1, 1],
        5: [0, 1, 0, 1, 1],
        6: [1, 1, 1, 1, 0],
        7: [1, 0, 1, 1, 1]
    }


    # Construct the spatial and dropout correlation tables
    spatial_correlation_table = construct_spatial_correlation_table(args, association_map)
    dropout_correlation_table = construct_dropout_correlation_table(args)
    edge_servers, edge_server_coverage = initialize_edge_servers(
        args.num_cells, args, association_map
    )
    # Construct dummy dict_users, dataset_train, net_glob_fed for testing/demo purposes
    dict_users, dataset_train, net_glob_fed = construct_dummy_data(args, data_class_list)

    # Dummy class_proportions for 5 classes
    class_proportions = [1/5] * 5
    devices = initialize_devices(
        args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args
    )
    for device in devices:
        device.data_class_list = data_class_list[device.id]
        device.data_quantity = sum(device.data_class_list)
        device.channel_gain_abs = association_map[device.id]['channel_gain_abs']
    
    Phase_1_example(args, devices, edge_servers, association_map, class_proportions, spatial_correlation_table)
    check_phase_1_example_feasibility(args, edge_servers, class_proportions)
    Phase_2_example(args, edge_servers, association_map, spatial_correlation_table, dropout_correlation_table)
    check_phase_2_example_feasibility(args, edge_servers, spatial_correlation_table)
    Phase_3_example(args, edge_servers, devices)

    return
    communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args)
    print(f"Communication Cost: {communication_cost}, Computation Cost: {computation_cost}, Dropout Cost: {drop_rate_cost}, System Cost: {system_cost}")





if __name__ == '__main__':
    main()