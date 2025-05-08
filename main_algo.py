from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices
from models.model_dataset_selection import Model_Dataset
import torch

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')


association_map = initialize_system(args.num_users, args.num_cells, args.cell_radius, args.num_antennas)
print("System Initialize Success!")

edge_servers = initialize_edge_servers(args.num_cells)
print("Edge Server Initialize Success!")


net_glob_IST, net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args) # we only use net_glob_fed for training
print("Model Dataset Initialize Success!")


devices = initialize_devices(args.num_users, dict_users, dataset_train, association_map, net_glob_fed)
print("Device Initialize Success!")

