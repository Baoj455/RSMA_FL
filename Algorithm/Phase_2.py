from utils.edge_server import EdgeServer

def Phase_2(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[dict]):
    for edge_server in edge_servers:
        # Sort the ungrouped devices in descending order by the channel strength
        devices = [d for d in edge_server.devices if d.group_idx == -1]
        devices.sort(key=lambda x: x.channel_gain[edge_server.id], reverse=True)
        group_set = []
        # Keep grouping until all devices are grouped
        while any(d.group_idx == -1 for d in devices):
            # step 2-1: Choose the ungrouped device with the highest channel strength
            for device in devices:
                if device.group_idx == -1:
                    current_group = [device]
                    break

            # step 2-2 to 2-6
            while len(current_group) < args.max_group_size:
                # 2-2: Calculate and sort the Average Spatial Correlation of all ungrouped devices 
                average_correlation_list = []
                for device in devices:
                    if device.group_idx == -1:
                        average_correlation = 0
                        for d in current_group:
                            average_correlation += correlation_tables[edge_server.id][d.id][device.id]
                        average_correlation = average_correlation / len(current_group)
                        average_correlation_list.append((device,average_correlation))
                # 2-3: Choose the device with the lowest average spatial correlation
                average_correlation_list.sort(key=lambda x: x[1])

            
                # 2-4: Calculate the bandwidth cost before and after adding device into group
                for device in average_correlation_list:
                    # Calculate the bandwidth cost before adding device into group
                    bw_cost_before = cal_bw_cost(current_group) + 1 / (device.cmn_rate + device.pvt_rate)
                    # Calculate the bandwidth cost after adding device into group
                    bw_cost_after = cal_bw_cost(current_group + [device])

                    if bw_cost_after < bw_cost_before:
                        current_group.append(device)
                        break
                if len(current_group) == args.max_group_size:
                    group_set.append(current_group)
                    for device in current_group:
                        device.group_idx = len(group_set) - 1
                
                
            
            









