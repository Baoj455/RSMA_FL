from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1, check_phase_1_feasibility
from Algorithm.Phase_2 import Phase_2, check_phase_2_feasibility
from Algorithm.Phase_3 import Phase_3, check_phase_3_feasibility
from Algorithm.Phase_4 import Phase_4
from utils.dropout import create_random_weight_importance, create_drop_mask
import torch
import pprint
from utils.cost import cal_group_cost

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

# print("\nDevice Data Statistics:")
# for device in devices:
#     print(f"\nDevice {device.id}:")
#     print(f"Total data quantity: {device.data_quantity}")
    
#     # Get class labels and counts
#     labels = dataset_train.targets.numpy()[list(dict_users[device.id])]
#     unique_labels, counts = torch.unique(torch.tensor(labels), return_counts=True)
    
#     print("Data distribution by class:")
#     for label, count in zip(unique_labels, counts):
#         print(f"Class {label}: {count} samples")

# print(f"Total data quantity: {sum(device.data_quantity for device in devices)}")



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

print("\nPhase 3 Edge Server and Group Results:")
total_cost = 0
for edge_server in edge_servers:
    print(f"\nEdge Server {edge_server.id}:")
    print(f"Total devices: {len(edge_server.devices)}")
    print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
    print(f"Data class distribution: {edge_server.get_data_class_list(args)}")
    
    print("\nGroups:")
    total_cost = 0
    for group_idx, group in enumerate(edge_server.group_set):
        print(f"\tGroup {group_idx}:")
        print(f"\tNumber of devices: {len(group)}")
        print("\tDevices:", [d.id for d in group])
        group_cost = cal_group_cost(group, args)
        print(f"\tGroup cost: {group_cost:.2f}")
        total_cost += group_cost
print(f"\nSystem cost: {total_cost:.2f}")

# Run Phase 4 device elimination and exchange
Phase_4(edge_servers, devices, class_proportions.tolist(), args)

print("\nFinal Edge Server and Group Results:")
total_cost = 0
for edge_server in edge_servers:
    print(f"\nEdge Server {edge_server.id}:")
    print(f"Total devices: {len(edge_server.devices)}")
    print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
    print(f"Data class distribution: {edge_server.get_data_class_list(args)}")
    
    print("\nGroups:")
    total_cost = 0
    for group_idx, group in enumerate(edge_server.group_set):
        print(f"\tGroup {group_idx}:")
        print(f"\tNumber of devices: {len(group)}")
        print("\tDevices:", [d.id for d in group])
        group_cost = cal_group_cost(group, args)
        print(f"\tGroup cost: {group_cost:.2f}")
        total_cost += group_cost
print(f"\nSystem cost: {total_cost:.2f}")





