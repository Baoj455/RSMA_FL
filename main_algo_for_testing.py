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

mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=300)

results = []

for time_threshold in tqdm(time_threshold_values, desc="Processing time thresholds"):
    args.time_threshold = time_threshold

    system_communication_cost = 0
    system_computation_cost = 0
    system_drop_rate_cost = 0
    system_cost = 0
    successful_runs = 0
    
    while successful_runs < num_runs:
        try:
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
            Phase_1(args, devices, edge_servers, association_map, class_proportions.tolist(), correlation_tables)
            print(f"Phase 1 Success for time threshold {time_threshold}!")
            check_phase_1_feasibility(args, edge_servers, class_proportions)

            Phase_2(args, edge_servers, association_map, correlation_tables, dropout_correlation_table)
            print(f"Phase 2 Success for time threshold {time_threshold}!")
            check_phase_2_feasibility(args, edge_servers, correlation_tables)

            Phase_3(args, edge_servers, devices)
            check_phase_3_feasibility(edge_servers)
            print(f"Phase 3 Success for time threshold {time_threshold}!")

            Phase_4(devices, edge_servers, class_proportions.tolist(), correlation_tables,args)
            check_phase_4_feasibility(devices, edge_servers, class_proportions.tolist(), args)
            print(f"Phase 4 Success for time threshold {time_threshold}!")

    #         # Calculate system costs
    #         system_communication_cost = 0
    #         system_computation_cost = 0
    #         system_drop_rate_cost = 0

    #         for edge_server in edge_servers:
    #             for group in edge_server.group_set:
    #                 system_communication_cost += 5 * cal_group_bw_cost(group, args)
    #                 system_computation_cost += cal_group_comp_cost(group)
    #                 system_drop_rate_cost += cal_group_drop_rate_cost(group)

    #         system_cost = system_communication_cost + system_computation_cost + system_drop_rate_cost

            successful_runs += 1
            print(f"Run {successful_runs} for time_threshold={time_threshold} succeeded.")
        except Exception as e:
            print(f"Error in run for time_threshold={time_threshold}: {e}")
            continue
    
    # # Calculate averages
    # avg_system_communication_cost = system_communication_cost / num_runs
    # avg_system_computation_cost = system_computation_cost / num_runs
    # avg_system_drop_rate_cost = system_drop_rate_cost / num_runs
    # avg_system_cost = system_cost / num_runs

    # results.append({
    #     'Time Threshold': time_threshold,
    #     'System Communication Cost': avg_system_communication_cost,
    #     'System Computation Cost': avg_system_computation_cost,
    #     'System Drop Rate Cost': avg_system_drop_rate_cost,
    #     'System Cost': avg_system_cost
    # })