from utils.edge_server import EdgeServer
from utils.device import Device
import numpy as np
from utils.RSMA import update_group_transmission_rate

# def Phase_2(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[dict]):
#     for edge_server in edge_servers:
#         # Sort the ungrouped devices in descending order by the channel strength
#         devices = [d for d in edge_server.devices if d.group_idx == -1]
#         devices.sort(key=lambda x: np.linalg.norm(x.channel_gain[edge_server.id])**2, reverse=True)
#         # Keep grouping until all devices are grouped
#         while any(d.group_idx == -1 for d in devices):
#             # step 2-1: Choose the ungrouped device with the highest channel strength
#             for device in devices:
#                 if device.group_idx == -1:
#                     edge_server.group_set.append([device])
#                     device.group_idx = len(edge_server.group_set) - 1
#                     break

#             # step 2-2 to 2-6
#             while len(edge_server.group_set[-1]) < args.max_group_size:
#                 # 2-2: Calculate and sort the Average Spatial Correlation of all ungrouped devices 
#                 average_correlation_list = []
#                 # Calculate average spatial correlation for each ungrouped device
#                 for device in devices:
#                     if device.group_idx == -1:
#                         # Sum correlations with all devices in current group
#                         correlations_sum = sum(
#                             correlation_tables[edge_server.id][d.id][device.id]
#                             for d in edge_server.group_set[-1]
#                         )
#                         # Calculate average correlation
#                         avg_correlation = correlations_sum / len(edge_server.group_set[-1])
#                         # Store device and its average correlation
#                         average_correlation_list.append((device, avg_correlation))
#                 # 2-3: Choose the device with the lowest average spatial correlation
#                 average_correlation_list.sort(key=lambda x: x[1])

            
#                 # 2-4: Calculate the bandwidth cost before and after adding device into group
#                 found_device = False
#                 for device, _ in average_correlation_list:
#                     # Calculate the bandwidth cost before adding device into group
#                     edge_server.group_set.append([device])
#                     update_group_transmission_rate(edge_server, edge_servers, args)
#                     bw_cost_before = cal_bw_cost(edge_server.group_set[-2]) + 1 / (device.cmn_rate + device.pvt_rate)
#                     edge_server.group_set.pop()
#                     # Calculate the bandwidth cost after adding device into group
#                     edge_server.group_set[-1].append(device)
#                     update_group_transmission_rate(edge_server, edge_servers, args)
#                     bw_cost_after = cal_bw_cost(edge_server.group_set[-1])
                    
#                     if bw_cost_after < bw_cost_before:
#                         device.group_idx = len(edge_server.group_set) - 1
#                         found_device = True
#                         break
#                     else:
#                         edge_server.group_set[-1].pop()
                    
#                 # If no device could be added to improve bandwidth cost, break the loop
#                 if not found_device:
#                     break
                
#     for edge_server in edge_servers:
#         update_group_transmission_rate(edge_server, edge_servers, args)
#         for group in edge_server.group_set:
#             update_group_cmn_pvt_part(group, args)

def Phase_2(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[dict]):
    for edge_server in edge_servers:
        # Get all devices in this edge server
        devices = edge_server.devices
        
        # Calculate number of groups needed based on max group size
        num_groups = -(-len(devices) // args.max_group_size)  # Ceiling division

        for _ in range(num_groups):
            # For each device, calculate its average spatial correlation with all other devices
            min_avg_correlation = float('inf')
            min_avg_correlation_device = None
            for device in devices:
                if device.group_idx == -1:
                    # Get args.max_group_size closest devices by correlation
                    device_correlations_list = []
                    for other_device in devices:
                        if other_device.id != device.id:
                            correlation = correlation_tables[edge_server.id][device.id][other_device.id]
                            device_correlations_list.append(correlation)
                    
                    # Sort correlations and take top max_group_size-1 values
                    device_correlations_list.sort()
                    top_correlations = device_correlations_list[:args.max_group_size-1]
                    
                    # Calculate average of top correlations
                    avg_correlation = sum(top_correlations) / (args.max_group_size-1) if top_correlations else 0
                    if avg_correlation < min_avg_correlation:
                        min_avg_correlation = avg_correlation
                        min_avg_correlation_device = device
            
            # Add device to group
            edge_server.group_set.append([min_avg_correlation_device])
            min_avg_correlation_device.group_idx = len(edge_server.group_set) - 1
        


        # Assign remaining devices to groups
        for device in devices:
            if device.group_idx != -1:
                continue
            bw_cost_list = []
            # Try adding device to each existing group
            for idx, group in enumerate(edge_server.group_set):
                if len(group) < args.max_group_size:
                    # Calculate bandwidth cost if device is added to this group
                    group.append(device)
                    update_group_transmission_rate(edge_server, edge_servers, args)
                    bw_cost_list.append((cal_bw_cost(edge_server.group_set), idx))
                    group.pop()
            
            # Try creating new group with just this device
            edge_server.group_set.append([device])
            update_group_transmission_rate(edge_server, edge_servers, args)
            bw_cost_list.append((cal_bw_cost(edge_server.group_set), len(edge_server.group_set) - 1))
            edge_server.group_set.pop()

            # Choose option with minimum bandwidth cost
            if bw_cost_list:  # Check if list is not empty
                min_bw_cost = min(bw_cost_list, key=lambda x: x[0])
                if min_bw_cost[1] == len(edge_server.group_set):    
                    edge_server.group_set.append([device])
                    device.group_idx = len(edge_server.group_set) - 1
                else:
                    edge_server.group_set[min_bw_cost[1]].append(device)
                    device.group_idx = min_bw_cost[1]
                
       


def cal_bw_cost(group_list: list[list[Device]]):
    bw_cost = 0
    for group in group_list:
        min_rate = float('inf')
        for device in group:
            min_rate = min(min_rate, device.cmn_rate + device.pvt_rate)
        bw_cost += 1 / min_rate
        
    return bw_cost

def check_phase_2_feasibility(args, edge_servers: list[EdgeServer], correlation_tables: list[dict]):
    for edge_server in edge_servers:
        print(f"\nEdge Server {edge_server.id} group set:")
        for i, group in enumerate(edge_server.group_set):
            print(f"Group {i}: {[device.id for device in group]}")
            
            # Calculate average spatial correlation within group
            total_correlation = 0
            num_pairs = 0
            for d1_idx, d1 in enumerate(group):
                for d2 in group[d1_idx+1:]:
                    total_correlation += correlation_tables[edge_server.id][d1.id][d2.id]
                    num_pairs += 1
            
            if num_pairs > 0:
                avg_correlation = total_correlation / num_pairs
                print(f"Average spatial correlation in Group {i}: {avg_correlation:.4f}")
            
            if len(group) > args.max_group_size:
                print(f"WARNING: Group {i} exceeds max_group_size of {args.max_group_size}")
        
    
            









