from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1, check_phase_1_feasibility
from Algorithm.Phase_2 import Phase_2, check_phase_2_feasibility
from Algorithm.Phase_3 import Phase_3, check_phase_3_feasibility
from utils.dropout import create_random_weight_importance, create_drop_mask
import torch
import pprint

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')


association_map, correlation_tables = initialize_system(args.num_users, args.num_cells, args.cell_radius, args.num_antennas)
print("System Initialize Success!")

edge_servers, edge_server_coverage = initialize_edge_servers(args.num_cells, args, association_map)
print("Edge Server Initialize Success!")

net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args, edge_server_coverage) # we only use net_glob_fed for training
class_proportions = initialize_global_class_proportions(dataset_train)

print("Model Dataset Initialize Success!")

devices = initialize_devices(args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args)
print("Device Initialize Success!")

weight_importance = create_random_weight_importance(devices, args)
create_drop_mask(devices, weight_importance, args)
print("Dropout Mask Creation Success!")

# Run Phase 1 device selection
Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)
check_phase_1_feasibility(args, edge_servers, class_proportions.tolist())

# Run Phase 2 device grouping
Phase_2(args, edge_servers, association_map, correlation_tables)
check_phase_2_feasibility(args, edge_servers, correlation_tables)

# Run Phase 3 dropout mask creation
Phase_3(edge_servers, devices, args)
check_phase_3_feasibility(edge_servers, args)

# # Print transmission rates for all devices
# print("\nTransmission Rates for All Devices:")
# for i, edge_server in enumerate(edge_servers):
#     print(f"\nEdge Server {i}:")
#     for j, group in enumerate(edge_server.group_set):
#         print(f"\nGroup {j}:")
#         for device in group:
#             print(f"  Device {device.id}:")
#             print(f"    Common Rate: {device.cmn_rate/1e6:.2f} Mbps")
#             print(f"    Private Rate: {device.pvt_rate/1e6:.2f} Mbps") 
#             print(f"    Total Rate: {(device.cmn_rate + device.pvt_rate)/1e6:.2f} Mbps")




