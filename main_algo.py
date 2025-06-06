from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.Phase_1 import Phase_1, check_phase_1_feasibility
from Algorithm.Phase_2 import Phase_2, check_phase_2_feasibility
from Algorithm.Phase_3 import Phase_3, check_phase_3_feasibility
from Algorithm.Phase_4 import Phase_4
from utils.dropout import create_random_weight_importance, create_drop_mask
import torch
from utils.cost import cal_group_cost, cal_group_bw_cost, cal_group_comp_cost, cal_group_drop_rate_cost
import pandas as pd
import os
from tqdm import tqdm

args = args_parser()
args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

num_runs = args.num_runs
time_threshold_values = range(2, 11, 2)  # 2 to 10 inclusive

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
            association_map, correlation_tables = initialize_system(args.num_users, args.num_cells, args.cell_radius, args.num_antennas)
            print("\nSystem Initialize Success!")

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
            print("Phase 1 Success!")

            # Run Phase 2 device grouping
            Phase_2(args, edge_servers, association_map, correlation_tables)
            print("Phase 2 Success!")

            # Run Phase 3 dropout mask creation
            Phase_3(edge_servers, devices, args)
            print("Phase 3 Success!")

            # Run Phase 4 device elimination and exchange
            Phase_4(edge_servers, devices, class_proportions.tolist(), args)
            print("Phase 4 Success!")

            for edge_server in edge_servers:
                for group in edge_server.group_set:
                    system_communication_cost += cal_group_bw_cost(group, args)
                    system_computation_cost += cal_group_comp_cost(group)
                    system_drop_rate_cost += cal_group_drop_rate_cost(group)

            system_cost = system_communication_cost + system_computation_cost + system_drop_rate_cost
            
            successful_runs += 1
            print(f"Run {successful_runs} for time_threshold={time_threshold} succeeded.")
        except Exception as e:
            print(f"Error in run for time_threshold={time_threshold}: {e}")
            continue

    # After all runs for this time_threshold
    avg_system_communication_cost = system_communication_cost / num_runs
    avg_system_computation_cost = system_computation_cost / num_runs 
    avg_system_drop_rate_cost = system_drop_rate_cost / num_runs
    avg_system_cost = system_cost / num_runs

    results.append({
        'Time Threshold': time_threshold,
        'Avg Communication Cost': avg_system_communication_cost,
        'Avg Computation Cost': avg_system_computation_cost,
        'Avg Drop Rate Cost': avg_system_drop_rate_cost,
        'Avg Total Cost': avg_system_cost
    })

# Save all results to Excel
results_df = pd.DataFrame(results)
output_dir = 'results'
os.makedirs(output_dir, exist_ok=True)
results_df.to_excel(os.path.join(output_dir, 'system_costs_time_threshold.xlsx'), index=False)

    








