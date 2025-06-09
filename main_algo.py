# from utils.options import args_parser
# from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
# from models.model_dataset_selection import Model_Dataset
# from Algorithm.Phase_1 import Phase_1
# from Algorithm.Phase_2 import Phase_2
# from Algorithm.Phase_3 import Phase_3
# from Algorithm.Phase_4 import Phase_4
# from utils.dropout import create_mask_pool, apply_mask_from_pool
# from utils.cost import cal_group_bw_cost, cal_group_comp_cost, cal_group_drop_rate_cost
# import torch
# import pandas as pd
# import os
# from tqdm import tqdm

# args = args_parser()
# args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

# # Initialize parameters
# num_runs = args.num_runs
# time_threshold_values = range(2, 11, 2)  # Example time threshold values

# mask_pool = create_mask_pool(args)

# results = []

# for time_threshold in tqdm(time_threshold_values, desc="Processing time thresholds"):
#     args.time_threshold = time_threshold

#     system_communication_cost = 0
#     system_computation_cost = 0
#     system_drop_rate_cost = 0
#     system_cost = 0
#     successful_runs = 0
    
#     while successful_runs < num_runs:
#         try:
#             # System initialization
#             association_map, correlation_tables = initialize_system(
#                 args.num_users, args.num_cells, args.cell_radius, args.num_antennas
#             )
#             print(f"\nSystem Initialize Success for time threshold {time_threshold}!")

#             edge_servers, edge_server_coverage = initialize_edge_servers(
#                 args.num_cells, args, association_map
#             )
#             print(f"Edge Server Initialize Success for time threshold {time_threshold}!")

#             # Model and dataset initialization
#             net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(
#                 args, edge_server_coverage
#             )
#             class_proportions = initialize_global_class_proportions(dataset_train)
#             print(f"Model Dataset Initialize Success for time threshold {time_threshold}!")

#             devices = initialize_devices(
#                 args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args
#             )
#             print(f"Device Initialize Success for time threshold {time_threshold}!")

#             # Handle mask application based on simulation mode
#             if args.sim:
#                 apply_mask_from_pool(devices, mask_pool)
#                 print(f"Mask application successful for time threshold {time_threshold}!")
#             else:
#                 print(f"Practical scenario: Mask creation will be handled during training for time threshold {time_threshold}")

#             # Execute algorithm phases
#             Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)
#             print(f"Phase 1 Success for time threshold {time_threshold}!")

#             Phase_2(args, edge_servers, association_map, correlation_tables)
#             print(f"Phase 2 Success for time threshold {time_threshold}!")

#             Phase_3(edge_servers, devices, args)
#             print(f"Phase 3 Success for time threshold {time_threshold}!")

#             Phase_4(edge_servers, devices, class_proportions.tolist(), args)
#             print(f"Phase 4 Success for time threshold {time_threshold}!")

#             # Calculate system costs
#             system_communication_cost = 0
#             system_computation_cost = 0
#             system_drop_rate_cost = 0

#             for edge_server in edge_servers:
#                 for group in edge_server.group_set:
#                     system_communication_cost += 5 * cal_group_bw_cost(group, args)
#                     system_computation_cost += cal_group_comp_cost(group)
#                     system_drop_rate_cost += cal_group_drop_rate_cost(group)

#             system_cost = system_communication_cost + system_computation_cost + system_drop_rate_cost

#             successful_runs += 1
#             print(f"Run {successful_runs} for time_threshold={time_threshold} succeeded.")
#         except Exception as e:
#             print(f"Error in run for time_threshold={time_threshold}: {e}")
#             continue
    
#     # Calculate averages
#     avg_system_communication_cost = system_communication_cost / num_runs
#     avg_system_computation_cost = system_computation_cost / num_runs
#     avg_system_drop_rate_cost = system_drop_rate_cost / num_runs
#     avg_system_cost = system_cost / num_runs

#     results.append({
#         'Time Threshold': time_threshold,
#         'System Communication Cost': avg_system_communication_cost,
#         'System Computation Cost': avg_system_computation_cost,
#         'System Drop Rate Cost': avg_system_drop_rate_cost,
#         'System Cost': avg_system_cost
#     })

# # Save results to Excel
# results_df = pd.DataFrame(results)
# output_dir = 'results'
# os.makedirs(output_dir, exist_ok=True)
# results_df.to_excel(os.path.join(output_dir, 'system_costs_time_threshold.xlsx'), index=False)


from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1
from Algorithm.Phase_2 import Phase_2
from Algorithm.Phase_3 import Phase_3
from Algorithm.Phase_4 import Phase_4
from utils.dropout import create_mask_pool, apply_mask_from_pool
from utils.cost import cal_group_bw_cost, cal_group_comp_cost, cal_group_drop_rate_cost
import torch
import pandas as pd
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import copy
import traceback

def single_run(args, time_threshold, mask_pool):
    """Execute a single run for a given time threshold"""
    args = copy.deepcopy(args)
    # Set time threshold for this run
    args.time_threshold = time_threshold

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
        print("apply mask")
        apply_mask_from_pool(devices, mask_pool)
        print("apply mask success")

    # Execute algorithm phases
    Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)
    Phase_2(args, edge_servers, association_map, correlation_tables)
    Phase_3(edge_servers, devices, args)
    Phase_4(edge_servers, devices, class_proportions.tolist(), args)

    # Calculate system costs
    system_communication_cost = 0
    system_computation_cost = 0
    system_drop_rate_cost = 0

    for edge_server in edge_servers:
        for group in edge_server.group_set:
            system_communication_cost += 5 * cal_group_bw_cost(group, args)
            system_computation_cost += cal_group_comp_cost(group)
            system_drop_rate_cost += cal_group_drop_rate_cost(group)

    system_cost = system_communication_cost + system_computation_cost + system_drop_rate_cost

    return {
        'communication_cost': system_communication_cost,
        'computation_cost': system_computation_cost,
        'drop_rate_cost': system_drop_rate_cost,
        'total_cost': system_cost,
        'time_threshold': time_threshold
    }
    

def main():
    args = args_parser()
    DEBUG_MODE = args.debug
    
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # Initialize parameters
    num_runs = args.num_runs
    time_threshold_values = range(2, 11, 2)  # Example time threshold values
    
    # Get number of CPU cores for multiprocessing
    max_workers = min(os.cpu_count(), num_runs)
    print(f"Using {max_workers} worker processes for parallel execution")

    all_results = []
    mask_pool = create_mask_pool(args, pool_size=50)

    for time_threshold in tqdm(time_threshold_values, desc="Processing time thresholds"):
        print(f"\nProcessing time threshold: {time_threshold}")

        threshold_results = []
        success_count = 0
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(single_run, args, time_threshold, mask_pool) for _ in range(500)]
            
            with tqdm(total=len(num_runs), desc="Processing runs") as pbar:
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=10)
                        threshold_results.append(result)
                        success_count += 1
                        pbar.update(1)

                    except Exception as e:
                        if DEBUG_MODE:
                            raise
                        else:
                            tqdm.write(f"[ERROR] time_threshold={time_threshold}\n{traceback.format_exc()}")
                    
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

        all_results.append({
            'time_threshold': time_threshold,
            'avg_communication_cost': avg_communication_cost,
            'avg_computation_cost': avg_computation_cost,
            'avg_drop_rate_cost': avg_drop_rate_cost,
            'avg_total_cost': avg_total_cost
        })

    # Save results to Excel
    results_df = pd.DataFrame(all_results)
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, 'system_costs_time_threshold.xlsx'), index=False)
    print(f"Results saved to {os.path.join(output_dir, 'system_costs_time_threshold.xlsx')}")

if __name__ == '__main__':
    main()
