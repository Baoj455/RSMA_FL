from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from utils.dropout import create_mask_pool, apply_mask_from_pool
import torch
from tqdm import tqdm
import copy
from Algorithm.MDSGD import MDSGD
from utils.cost import cal_system_cost
import random, numpy as np

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

# Initialize parameters
num_runs = args.num_runs
num_devices_values = [30, 60, 90, 150, 180]  # Example num_devices values

mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=300)

for num_devices in tqdm(num_devices_values, desc="Processing num_devices"):
    system_communication_cost = 0
    system_computation_cost = 0
    system_drop_rate_cost = 0
    system_cost = 0
    successful_runs = 0

    for i in range(400):
        try:
            print(f"\nRun {i}")
            results = []
            # Set same seed
            seed = i  # You can adjust the seed based on run id
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            # Reinitialize the environment
            args_copy = copy.deepcopy(args)
            args_copy.num_users = num_devices
            association_map, correlation_tables = initialize_system(
                args_copy.num_users, args_copy.num_cells, args_copy.cell_radius, args_copy.num_antennas
            )
            edge_servers, edge_server_coverage = initialize_edge_servers(
                args_copy.num_cells, args_copy, association_map
            )
            net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(
                args_copy, edge_server_coverage
            )
            class_proportions = initialize_global_class_proportions(dataset_train)
            devices = initialize_devices(
                args_copy.num_users, dict_users, dataset_train, association_map, net_glob_fed, args_copy
            )
            if args_copy.sim:
                dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
            else:
                dropout_correlation_table = None

            # Execute the corresponding algorithm
            MDSGD(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table)
            communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args_copy)

            total_drop_rate = 0
            total_devices = 0
            for device in devices:
                if device.selected != -1:
                    total_drop_rate += device.drop_rate
                    total_devices += 1
            avg_drop_rate = total_drop_rate / total_devices if total_devices > 0 else 0

            results.append({
                'communication_cost': communication_cost,
                'computation_cost': computation_cost,
                'drop_rate_cost': drop_rate_cost,
                'total_cost': system_cost,
                'avg_drop_rate': avg_drop_rate
            })

            successful_runs += 1

            if successful_runs >= num_runs:
                break

        except Exception as e:
            print(f"Error in run {i}: {e}")
            
    avg_communication_cost = sum(result['communication_cost'] for result in results) / num_runs
    avg_computation_cost = sum(result['computation_cost'] for result in results) / num_runs
    avg_drop_rate_cost = sum(result['drop_rate_cost'] for result in results) / num_runs
    avg_total_cost = sum(result['total_cost'] for result in results) / num_runs
    avg_drop_rate = sum(result['avg_drop_rate'] for result in results) / num_runs
    
    print(f"num_devices: {num_devices} - MDSGD: Communication Cost: {avg_communication_cost:.4f}, Computation Cost: {avg_computation_cost:.4f}, Drop Rate Cost: {avg_drop_rate_cost:.4f}, Total Cost: {avg_total_cost:.4f}, Avg Drop Rate: {avg_drop_rate:.4f}")