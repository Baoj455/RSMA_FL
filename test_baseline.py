from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Baseline.GBA import GBA
from Baseline.SGG import SGG
from Baseline.CDC import CDC
from Baseline.WRDD import WRDD
from utils.dropout import create_mask_pool, apply_mask_from_pool
import torch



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
# SGG(edge_servers, args)
CDC(edge_servers, 0.5, correlation_tables, args)
# for edge_server in edge_servers:
#     print(f"\nEdge Server {edge_server.id}:")
#     for group_idx, group in enumerate(edge_server.group_set):
#         print(f"  Group {group_idx}:")
#         for device in group:
#             print(f"    Device {device.id}: common rate = {device.cmn_rate}, private rate = {device.pvt_rate}")

WRDD(edge_servers, devices, args)
for edge_server in edge_servers:
    print(f"Edge server {edge_server.id}: selected {len(edge_server.devices)} devices")
    for group_idx, group in enumerate(edge_server.group_set):
        print(f"Edge server {edge_server.id}: group {group_idx}: {[device.id for device in group]} devices, group dropout rate: {group[0].drop_rate}")
