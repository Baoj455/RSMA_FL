from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_system_cost
import torch
import pandas as pd
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import copy
import traceback
from Baseline.baseline_algo import baseline1, baseline2, baseline3, baseline4
import random, numpy as np, torch

# Run for command line: python main_algo_num_device.py --sim --num_workers=10


def single_run(args, num_devices, mask_pool, dropout_correlation_table_pool, base_seed=0):
    algo_list = [
        ('MDSGD', MDSGD),
        ('baseline1', baseline1),
        ('baseline2', baseline2),
        ('baseline3', baseline3),
        ('baseline4', baseline4),
    ]
    results = {}
    
    # Set same seed
    seed = base_seed  # You can adjust the seed based on run id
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

    # Copy the enviroment for back up
    devices_backup = copy.deepcopy(devices)
    edge_servers_backup = copy.deepcopy(edge_servers)

    for algo_name, algo_func in algo_list:
        # Initialize the enviroment for each algorithm
        devices = copy.deepcopy(devices_backup)
        edge_servers = copy.deepcopy(edge_servers_backup)
        # Execute the corresponding algorithm
        algo_func(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table)
        communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args_copy)

        total_drop_rate = 0
        total_devices = 0
        for device in devices:
            if device.selected != -1:
                total_drop_rate += device.drop_rate
                total_devices += 1
        avg_drop_rate = total_drop_rate / total_devices if total_devices > 0 else 0

        results[algo_name] = {
            'communication_cost': communication_cost,
            'computation_cost': computation_cost,
            'drop_rate_cost': drop_rate_cost,
            'total_cost': system_cost,
            'avg_drop_rate': avg_drop_rate
        }
        
    return results


def main():
    args = args_parser()
    DEBUG_MODE = args.debug
    
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # Initialize parameters
    num_runs = args.num_runs
    num_devices_values = [30, 60, 90, 150, 180]  # Example num_devices values
    
    # Get number of CPU cores for multiprocessing
    max_workers = min(args.num_workers, num_runs)
    print(f"Using {max_workers} worker processes for parallel execution")

    all_results = []

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)

    for num_devices in tqdm(num_devices_values, desc="Processing num_devices"):
        print(f"\nProcessing num_devices: {num_devices}")

        num_devices_results = []
        success_count = 0
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(single_run, args, num_devices, mask_pool, dropout_correlation_table_pool, base_seed=i) for i in range(400)]
            
            with tqdm(total=num_runs, desc="Processing runs") as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=1)
                        num_devices_results.append(result)
                        success_count += 1
                        pbar.update(1)

                    except Exception as e:
                        if not DEBUG_MODE:
                            tqdm.write(f"[ERROR] num_devices={num_devices}\n{traceback.format_exc()}")
                    
                    if success_count >= num_runs:
                        for f in futures:
                            if not f.done():
                                f.cancel()
                        break

        # Calculate averages
        print(f"Success count: {success_count}")
        for algo in ['MDSGD', 'baseline1', 'baseline2', 'baseline3', 'baseline4']:
            avg_communication_cost = sum(result[algo]['communication_cost'] for result in num_devices_results) / success_count
            avg_computation_cost = sum(result[algo]['computation_cost'] for result in num_devices_results) / success_count
            avg_drop_rate_cost = sum(result[algo]['drop_rate_cost'] for result in num_devices_results) / success_count
            avg_total_cost = sum(result[algo]['total_cost'] for result in num_devices_results) / success_count
            avg_drop_rate = sum(result[algo]['avg_drop_rate'] for result in num_devices_results) / success_count

            all_results.append({
                'algo': algo,
                'num_devices': num_devices,
                'avg_communication_cost': avg_communication_cost,
                'avg_computation_cost': avg_computation_cost,
                'avg_drop_rate_cost': avg_drop_rate_cost,
                'avg_total_cost': avg_total_cost,
                'avg_drop_rate': avg_drop_rate
            })

    # Save results to Excel
    results_df = pd.DataFrame(all_results)

    # Sort the results by algorithm and num_devices
    algo_order = ['MDSGD', 'baseline1', 'baseline2', 'baseline3', 'baseline4']
    results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
    results_df = results_df.sort_values(by=['algo', 'num_devices'])

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, 'system_costs_num_devices.xlsx'), index=False)
    print(f"Results saved to {os.path.join(output_dir, 'system_costs_num_devices.xlsx')}")

if __name__ == '__main__':
    main()








