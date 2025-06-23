from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Baseline.GBA import GBA
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_group_bw_cost, cal_group_comp_cost, cal_group_drop_rate_cost
import torch
import pandas as pd
import os
from tqdm import tqdm

from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1, check_phase_1_feasibility
from Algorithm.Phase_2 import Phase_2, check_phase_2_feasibility
from Algorithm.Phase_3 import Phase_3, check_phase_3_feasibility
from Algorithm.Phase_4 import Phase_4, check_phase_4_feasibility
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_group_bw_cost, cal_group_comp_cost, cal_group_drop_rate_cost
import torch
import pandas as pd
import os
from tqdm import tqdm

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

# Initialize parameters
num_runs = args.num_runs
time_threshold_values = range(2, 11, 2)  # Example time threshold values

mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)

results = []
time_threshold = args.time_threshold
# System initialization
association_map, correlation_tables = initialize_system(
    args.num_users, args.num_cells, args.cell_radius, args.num_antennas
)
print(f"\nSystem Initialize Success for time threshold {time_threshold}!")

edge_servers, edge_server_coverage = initialize_edge_servers(
    args.num_cells, args, association_map
)
print(f"Edge Server Initialize Success for time threshold {time_threshold}!")

# Model and dataset initialization
net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(
    args, edge_server_coverage
)
class_proportions = initialize_global_class_proportions(dataset_train)
print(f"Model Dataset Initialize Success for time threshold {time_threshold}!")

devices = initialize_devices(
    args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args
)
print(f"Device Initialize Success for time threshold {time_threshold}!")

# for device in devices:
#     print(f"Device {device.id}: {device.data_quantity}, {device.data_class_list}")


# Handle mask application based on simulation mode
if args.sim:
    dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    print(f"Mask and dropout correlation table application successful for time threshold {time_threshold}!")
else:
    print(f"Practical scenario: Mask creation will be handled during training for time threshold {time_threshold}")

# Execute algorithm phases
GBA(devices, edge_servers, class_proportions, args)
for edge_server in edge_servers:
    device_ids = [device.id for device in edge_server.devices]
    print(f"Edge server {edge_server.id}: selected {len(device_ids)} devices: {device_ids}")
