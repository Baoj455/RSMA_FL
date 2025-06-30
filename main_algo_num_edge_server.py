from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system, initialize_devices, initialize_global_class_proportions
from models.model_dataset_selection import Model_Dataset
from Algorithm.MDSGD import MDSGD
from utils.dropout import create_mask_pool, apply_mask_from_pool, cal_number_of_weights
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


# Run for command line: python main_algo_time_threshold.py --sim --num_workers=10 --num_runs=20


def single_run(args, num_edge_servers, coverage, mask_pool, dropout_correlation_table_pool, base_seed=0):
    algo_list = [
        ('MDSGD', MDSGD),
        ('SGC+CADD', baseline1),
        ('CDC+CADD', baseline2),
        ('SGC+WRDD', baseline3),
        ('CDC+WRDD', baseline4),
    ]
    results = {}
    for algo_name, algo_func in algo_list:
        # Set same seed
        import random, numpy as np, torch
        seed = base_seed  # You can adjust the seed based on run id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Reinitialize the environment
        args_copy = copy.deepcopy(args)
        args_copy.num_cells = num_edge_servers
        args_copy.cell_radius = coverage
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
        algo_func(args_copy, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table)
        communication_cost, computation_cost, drop_rate_cost, system_cost = cal_system_cost(devices, edge_servers, args_copy)

        # Calculate the average drop rate and the number of selected devices
        total_drop_rate = 0
        total_devices = 0
        for device in devices:
            if device.selected != -1:
                total_drop_rate += device.drop_rate
                total_devices += 1
        avg_drop_rate = total_drop_rate / total_devices if total_devices > 0 else 0

        # Calculate the data rate  and CR mismatch of each device
        total_sum_rate = 0
        total_common_rate = 0
        total_private_rate = 0
        total_CR_mismatch = 0
        for device in devices:
            if device.selected != -1:
                total_sum_rate += device.pvt_rate + device.cmn_rate
                total_common_rate += device.cmn_rate
                total_private_rate += device.pvt_rate
                common_part_size = cal_number_of_weights(device.cmn_part)
                drop_mask_size = cal_number_of_weights(device.drop_mask)
                
                # Debug: Check for potential issues
                if drop_mask_size == 0:
                    print(f"Warning: Device {device.id} has zero drop_mask_size")
                    continue
                    
                if device.cmn_rate + device.pvt_rate == 0:
                    print(f"Warning: Device {device.id} has zero total rate")
                    continue
                
                weight_ratio = common_part_size / drop_mask_size
                rate_ratio = device.cmn_rate / (device.cmn_rate + device.pvt_rate)
                CR_mismatch = abs(weight_ratio - rate_ratio)
                
                # Debug: Check for extreme values
                if CR_mismatch > 1:
                    print(f"Warning: Device {device.id} has CR_mismatch > 1: {CR_mismatch}")
                    print(f"  weight_ratio: {weight_ratio}, rate_ratio: {rate_ratio}")
                    print(f"  common_part_size: {common_part_size}, drop_mask_size: {drop_mask_size}")
                    print(f"  cmn_rate: {device.cmn_rate}, pvt_rate: {device.pvt_rate}")
                
                total_CR_mismatch += CR_mismatch
                
        avg_sum_rate = total_sum_rate / total_devices if total_devices > 0 else 0
        avg_common_rate = total_common_rate / total_devices if total_devices > 0 else 0
        avg_private_rate = total_private_rate / total_devices if total_devices > 0 else 0
        avg_CR_mismatch = total_CR_mismatch / total_devices if total_devices > 0 else 0

        results[algo_name] = {
            'communication_cost': communication_cost,
            'computation_cost': computation_cost,
            'dropout_cost': drop_rate_cost,
            'total_cost': system_cost,
            'avg_drop_rate': avg_drop_rate,
            'num_selected_devices': total_devices,
            'avg_sum_rate': avg_sum_rate,
            'avg_common_rate': avg_common_rate,
            'avg_private_rate': avg_private_rate,
            'avg_CR_mismatch': avg_CR_mismatch
        }
    return results


def main():
    args = args_parser()
    DEBUG_MODE = args.debug
    
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # Initialize parameters
    num_runs = args.num_runs
    num_edge_servers_and_coverage = [(2, 367), (3, 300), (4, 259), (5, 232)] # Keep the total system coverage the same
    
    # Reduce the number of workers to prevent resource exhaustion
    # Use fewer workers than CPU cores to leave resources for the system
    max_workers = min(args.num_workers, num_runs, 4)  # Limit to 4 workers max
    print(f"Using {max_workers} worker processes for parallel execution")

    all_results = []

    if args.sim:
        mask_pool, dropout_correlation_table_pool = create_mask_pool(args, mask_pool_size=600)

    for num_edge_servers, coverage in tqdm(num_edge_servers_and_coverage, desc="Processing num edge servers and coverage"):
        print(f"\nProcessing num edge servers: {num_edge_servers}, coverage: {coverage}")

        num_devices_results = []
        success_count = 0
        
        # Process in smaller batches to manage memory better
        batch_size = max_workers * 2  # Process 2 batches per worker
        total_batches = (400 + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, 400)
            current_batch_size = end_idx - start_idx
            
            print(f"Processing batch {batch_idx + 1}/{total_batches} (runs {start_idx + 1}-{end_idx})")
            
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Only create futures for the current batch
                futures = [
                    executor.submit(single_run, args, num_edge_servers, coverage, mask_pool, dropout_correlation_table_pool, base_seed=i) 
                    for i in range(start_idx, end_idx)
                ]
                
                with tqdm(total=current_batch_size, desc=f"Batch {batch_idx + 1}") as pbar:
                    for future in as_completed(futures):
                        try:
                            result = future.result(timeout=300)  # 5 minute timeout
                            num_devices_results.append(result)
                            success_count += 1
                            pbar.update(1)
                        except TimeoutError:
                            if DEBUG_MODE:
                                tqdm.write(f"[TIMEOUT] num_edge_servers={num_edge_servers}")
                            else:
                                tqdm.write(f"[TIMEOUT] num_edge_servers={num_edge_servers}")
                        except Exception as e:
                            if DEBUG_MODE:
                                tqdm.write(f"[ERROR] num_edge_servers={num_edge_servers}: {str(e)}")
                                traceback.print_exc()
                            else:
                                tqdm.write(f"[ERROR] num_edge_servers={num_edge_servers}")
                        
                        # Check if we have enough successful runs
                        if success_count >= num_runs:
                            break
                
                # Clean up futures
                for f in futures:
                    if not f.done():
                        f.cancel()
            
            # Check if we have enough successful runs
            if success_count >= num_runs:
                break

        # Calculate averages
        print(f"Success count: {success_count}")
        for algo in ['MDSGD', 'SGC+CADD', 'CDC+CADD', 'SGC+WRDD', 'CDC+WRDD']:
            avg_communication_cost = sum(result[algo]['communication_cost'] for result in num_devices_results) / success_count
            avg_computation_cost = sum(result[algo]['computation_cost'] for result in num_devices_results) / success_count
            avg_dropout_cost = sum(result[algo]['dropout_cost'] for result in num_devices_results) / success_count
            avg_total_cost = sum(result[algo]['total_cost'] for result in num_devices_results) / success_count
            avg_drop_rate = sum(result[algo]['avg_drop_rate'] for result in num_devices_results) / success_count
            num_selected_devices = sum(result[algo]['num_selected_devices'] for result in num_devices_results) / success_count
            avg_sum_rate = sum(result[algo]['avg_sum_rate'] for result in num_devices_results) / success_count
            avg_common_rate = sum(result[algo]['avg_common_rate'] for result in num_devices_results) / success_count
            avg_private_rate = sum(result[algo]['avg_private_rate'] for result in num_devices_results) / success_count
            avg_CR_mismatch = sum(result[algo]['avg_CR_mismatch'] for result in num_devices_results) / success_count

            all_results.append({
                'algo': algo,
                'num_edge_servers': num_edge_servers,
                'avg_communication_cost': avg_communication_cost,
                'avg_computation_cost': avg_computation_cost,
                'avg_dropout_cost': avg_dropout_cost,
                'avg_total_cost': avg_total_cost,
                'avg_drop_rate': avg_drop_rate,
                'num_selected_devices': num_selected_devices,
                'avg_sum_rate': avg_sum_rate,
                'avg_common_rate': avg_common_rate,
                'avg_private_rate': avg_private_rate,
                'avg_CR_mismatch': avg_CR_mismatch
            })

    # Save results to Excel
    results_df = pd.DataFrame(all_results)

    # Sort the results by algorithm and num_devices
    algo_order = ['MDSGD', 'SGC+CADD', 'CDC+CADD', 'SGC+WRDD', 'CDC+WRDD']
    results_df['algo'] = pd.Categorical(results_df['algo'], categories=algo_order, ordered=True)
    results_df = results_df.sort_values(by=['algo', 'num_edge_servers'])

    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    results_df.to_excel(os.path.join(output_dir, 'system_costs_num_edge_server.xlsx'), index=False)
    print(f"Results saved to {os.path.join(output_dir, 'system_costs_num_edge_server.xlsx')}")

if __name__ == '__main__':
    main()