from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1
from Algorithm.Phase_2 import Phase_2
from Algorithm.Phase_3 import Phase_3
from Algorithm.Phase_4 import Phase_4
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


# Run for command line: python main_algo_dropout_penalty.py --sim --num_workers=10


def single_run(args, dropout_penalty, mask_pool, dropout_correlation_table_pool):
    
    """Execute a single run for a given dropout penalty"""
    args = copy.deepcopy(args)
    # Set dropout penalty for this run
    args.dropout_penalty = dropout_penalty

    # System initialization
    association_map, correlation_tables = initialize_system(
        args.num_users, args.num_cells, args.cell_radius, args.num_antennas
    )

    edge_servers, edge_server_coverage = initialize_edge_servers(
        args.num_cells, args, association_map
    )

    # Model and dataset initialization
    net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(
        args, edge_server_coverage
    )
    class_proportions = initialize_global_class_proportions(dataset_train)

    devices = initialize_devices(
        args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args
    )

    # Handle mask application based on simulation mode
    if args.sim:
        dropout_correlation_table = apply_mask_from_pool(devices, mask_pool, dropout_correlation_table_pool)
    else:
        dropout_correlation_table = None

    # Execute algorithm phases
    Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)
    Phase_2(args, edge_servers, association_map, correlation_tables, dropout_correlation_table)
    Phase_3(args, edge_servers, devices)
    Phase_4(devices, edge_servers, class_proportions.tolist(), correlation_tables,args)

    # Calculate system costs
    system_communication_cost = 0
    system_computation_cost = 0
    system_drop_rate_cost = 0
    system_communication_cost, system_computation_cost, system_drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args)
    
    total_drop_rate = 0
    total_devices = 0
    for device in devices:
        if device.selected != -1:
            total_drop_rate += device.drop_rate
            total_devices += 1
    avg_drop_rate = total_drop_rate / total_devices if total_devices > 0 else 0

    return {
        'communication_cost': system_communication_cost,
        'computation_cost': system_computation_cost,
        'drop_rate_cost': system_drop_rate_cost,
        'total_cost': system_cost,
        'dropout_penalty': dropout_penalty,
        'avg_drop_rate': avg_drop_rate
    }

    

def main():
    args = args_parser()
    DEBUG_MODE = args.debug
    
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # Initialize parameters
    num_runs = args.num_runs
    dropout_penalty_values = range(20, 101, 20)  # Example dropout penalty values
    
    # Get number of CPU cores for multiprocessing
    max_workers = min(args.num_workers, num_runs)
    print(f"Using {max_workers} worker processes for parallel execution")

    all_results = []

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)

    for dropout_penalty in tqdm(dropout_penalty_values, desc="Processing dropout penalties"):
        print(f"\nProcessing dropout penalty: {dropout_penalty}")

        threshold_results = []
        success_count = 0
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(single_run, args, dropout_penalty, mask_pool, dropout_correlation_table_pool) for _ in range(1000)]
            
            with tqdm(total=num_runs, desc="Processing runs") as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=1)
                        threshold_results.append(result)
                        success_count += 1
                        pbar.update(1)

                    except Exception as e:
                        if not DEBUG_MODE:
                            tqdm.write(f"[ERROR] dropout_penalty={dropout_penalty}\n{traceback.format_exc()}")
                    
                    if success_count >= num_runs:
                        for f in futures:
                            if not f.done():
                                f.cancel()
                        break




        # Calculate averages
        print(f"Success count: {success_count}")
        avg_communication_cost = sum(result['communication_cost'] for result in threshold_results) / success_count
        avg_computation_cost = sum(result['computation_cost'] for result in threshold_results) / success_count
        avg_drop_rate_cost = sum(result['drop_rate_cost'] for result in threshold_results) / success_count
        avg_total_cost = sum(result['total_cost'] for result in threshold_results) / success_count
        avg_drop_rate = sum(result['avg_drop_rate'] for result in threshold_results) / success_count

        all_results.append({
            'dropout_penalty': dropout_penalty,
            'avg_communication_cost': avg_communication_cost,
            'avg_computation_cost': avg_computation_cost,
            'avg_drop_rate_cost': avg_drop_rate_cost,
            'avg_total_cost': avg_total_cost,
            'avg_drop_rate': avg_drop_rate
        })

    # Save results to Excel
    results_df = pd.DataFrame(all_results)
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, 'system_costs_dropout_penalty.xlsx'), index=False)
    print(f"Results saved to {os.path.join(output_dir, 'system_costs_dropout_penalty.xlsx')}")

if __name__ == '__main__':
    main()
