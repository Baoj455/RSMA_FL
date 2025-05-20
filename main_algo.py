from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1
import torch
import pprint

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')


association_map, correlation_tables = initialize_system(args.num_users, args.num_cells, args.cell_radius, args.num_antennas)
print("System Initialize Success!")

edge_servers = initialize_edge_servers(args.num_cells, args)
print("Edge Server Initialize Success!")


net_glob_IST, net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args) # we only use net_glob_fed for training

# Calculate class distribution in the training dataset
total_samples = len(dataset_train)
class_counts = torch.zeros(len(dataset_train.classes))  # Get number of classes from dataset
for _, label in dataset_train:
    class_counts[label] += 1
class_proportions = class_counts / total_samples


print("Model Dataset Initialize Success!")



devices = initialize_devices(args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args)
print("Device Initialize Success!")

# Run Phase 1 device selection
Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)

# Print results
print("\nPhase 1 Device Selection Results:")
for i, edge_server in enumerate(edge_servers):
    
    print(f"\nEdge Server {i}:")
    print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
    print("Selected devices:", [device.id for device in edge_server.devices])
    print("Selected devices number:", len(edge_server.devices))
    
    # Print class distribution
    data_dist = edge_server.get_data_class_list(args)
    total = sum(data_dist)
    print("\nClass Distribution:")
    for label, count in enumerate(data_dist):
        proportion = count / total if total > 0 else 0
        print(f"Class {label}: {count} samples ({proportion:.2%})")
        if abs(proportion - class_proportions[label]) > args.data_class_threshold:
            print(f"  ⚠️ Warning: Class {label} proportion ({proportion:.2%}) is over threshold ({args.data_class_threshold:.2%})")




