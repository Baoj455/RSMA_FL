from utils.edge_server import EdgeServer
from utils.device import Device
from utils.cost import cal_group_cost, cal_group_bw_cost, device_bw_cost, single_device_cost
from utils.RSMA import update_server_transmission_rate

def Phase_4(edge_servers: list[EdgeServer], devices: list[Device], class_proportions: list[float], args):
    
    # Track which devices have been processed
    devices_state = {device.id: False for device in devices}
    
    # Process each edge server and group
    for edge_server in edge_servers:
        group_idx = 0
        while group_idx < len(edge_server.group_set):
            group = edge_server.group_set[group_idx]
            # Keep processing group until all devices are handled
            while not all(devices_state[device.id] for device in group):
                group_modified = False

                # Try to eliminate a device from the group
                selected_device, group_modified = device_elimination(edge_server, group_idx, devices_state, class_proportions, args, edge_servers, devices)

                # Mark device as processed
                devices_state[selected_device.id] = True

                if group_modified:
                    group_idx -= 1
                    break
                
            group_idx += 1


                                            
def device_elimination(edge_server: EdgeServer, group_idx: int, devices_state: dict[int, bool], class_proportions: list[float], args, edge_servers: list[EdgeServer], devices: list[Device]):     
    
    # Find unprocessed device with highest cost in group
    max_device_cost = float('-inf')
    selected_device = None
    group = edge_server.group_set[group_idx]
    
    for device in group:
        if not devices_state[device.id]:
            cost = single_device_cost(device, args)
            if cost > max_device_cost:
                max_device_cost = cost
                selected_device = device
    
    if selected_device is None:
        raise ValueError("Empty group!!")
        
    # Store previous state before elimination
    prev_group_cost = cal_group_cost(group, args)
    
    # Eliminate the selected device
    edge_server.delete_device(selected_device)

    # -1 means after elimination of device, the group will be empty and also eliminated
    if len(group) == 0:
        prev_group_idx, group_modified = -1, True   
    else:
        prev_group_idx, group_modified = group_idx, False

    # update transmission rate (reallocated power and transmission rate)
    for e in edge_servers:
        update_server_transmission_rate(e, edge_servers, args)


    # Check if constraints are satisfied after removal
    if check_data_constraint(edge_server, edge_servers, class_proportions, args):
    # If constraints still satisfied after removal, try exchanging with device from another group
        exchange_with_selected_device(edge_servers, selected_device, class_proportions, args)
    else:
    # Otherwise try exchanging with an unselected device
        exchange_with_unselected_device(devices, edge_servers, selected_device, class_proportions, edge_server, prev_group_idx, prev_group_cost, args)
                

    return selected_device, group_modified
        
def exchange_with_selected_device(edge_servers: list[EdgeServer], selected_device: Device, class_proportions: list[float], args):
    # Get edge servers this device can connect to
    connectable_edge_servers = [edge_servers[i] for i in selected_device.connected_edge_server_ids]
    groups_bw_cost = []
    
    # Get all groups and their costs
    for edge_server in connectable_edge_servers:
        for group_idx, group in enumerate(edge_server.group_set):
            groups_bw_cost.append((cal_group_bw_cost(group, args), edge_server, group_idx))
            
    # Try exchanging with highest cost groups first
    groups_bw_cost.sort(key=lambda x: x[0], reverse=True)

    for bw_cost, edge_server, group_idx in groups_bw_cost:
        group = edge_server.group_set[group_idx]
        prev_cost = cal_group_cost(group, args)

        # Find device with highest bandwidth cost to exchange
        max_bw_device = max(group, key=lambda d: device_bw_cost(d, args), default=None)
        if max_bw_device is None:
            raise ValueError("Empty group!!")

        # Try exchanging devices
        edge_server.add_device(selected_device, group_idx)
        edge_server.delete_device(max_bw_device)
        update_server_transmission_rate(edge_server, edge_servers, args)

        # Keep exchange if it improves cost while satisfying constraints
        if (check_data_constraint(edge_server, edge_servers, class_proportions, args) and
            cal_group_cost(group, args) < prev_cost):
            return
            
        # Otherwise revert changes
        edge_server.add_device(max_bw_device, group_idx)
        edge_server.delete_device(selected_device)
        update_server_transmission_rate(edge_server, edge_servers, args)

def exchange_with_unselected_device(devices: list[Device], edge_servers: list[EdgeServer], selected_device: Device, class_proportions: list[float], edge_server: EdgeServer, group_idx: int, prev_group_cost: float, args):
    if selected_device is None:
        raise ValueError("Empty group!!")
    
    # Ensure group exists at index
    if group_idx == -1:
        edge_server.group_set.append([])
        group_idx = len(edge_server.group_set) - 1
    
    group = edge_server.group_set[group_idx]
    
    # Try exchanging with each unselected device
    for device in devices:
        if device.selected == -1 and edge_server.id in device.connected_edge_server_ids:
            # Copy dropout settings from selected device
            device.drop_rate = selected_device.drop_rate
            device.drop_mask = device.different_drop_rate_masks[device.drop_rate]
            
            # Try device exchange
            if group_idx >= len(edge_server.group_set):
                edge_server.group_set.append([])
            edge_server.add_device(device, group_idx)
            update_server_transmission_rate(edge_server, edge_servers, args)

            # Keep exchange if it improves cost while satisfying constraints
            if (check_data_constraint(edge_server, edge_servers, class_proportions, args) and
                cal_group_cost(group, args) < prev_group_cost):
                return
            
            # Otherwise revert this attempt and try next device
            edge_server.delete_device(device)
            device.drop_rate = 0
            device.drop_mask = device.different_drop_rate_masks[device.drop_rate]
            update_server_transmission_rate(edge_server, edge_servers, args)

    for device in devices:
        for edge_server_id in device.connected_edge_server_ids:
            if edge_server_id not in device.channel_gain.keys():
                raise ValueError("Device can not connect to edge server!!")



    # If no device can be exchanged, revert changes
    if group_idx >= len(edge_server.group_set):
        edge_server.group_set.append([])
    edge_server.add_device(selected_device, group_idx)
    update_server_transmission_rate(edge_server, edge_servers, args)

    return

def check_data_balance(args, edge_server_id: int, edge_servers: list[EdgeServer]):
    # Check data quantity difference between edge servers is within threshold
    for i in range(len(edge_servers)):
        if i == edge_server_id:
            continue
        data_diff = edge_servers[edge_server_id].get_total_data_quantity() - edge_servers[i].get_total_data_quantity()
        if abs(data_diff) > args.data_balance_threshold:
            return False
    return True

def check_data_class_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer], class_proportions: list[float]):
    # Check class distribution matches target proportions within threshold
    data_class_list = edge_servers[edge_server_id].get_data_class_list(args)
    total_data = edge_servers[edge_server_id].get_total_data_quantity()
    
    if total_data == 0:
        return False
    
    for i in range(len(class_proportions)):
        if abs(data_class_list[i]/total_data - class_proportions[i]) > args.data_class_threshold:
            return False
            
    return True

def check_data_quantity_constraint(args, edge_servers: list[EdgeServer]):
    # Check all edge servers have minimum required data quantity
    for edge_server in edge_servers:
        if edge_server.get_total_data_quantity() < args.data_quantity_threshold:
            return False
    return True

def check_data_constraint(edge_server: EdgeServer, edge_servers: list[EdgeServer], class_proportions: list[float], args):
    # Check all data constraints are satisfied
    return (check_data_balance(args, edge_server.id, edge_servers) and
            check_data_class_constraint(args, edge_server.id, edge_servers, class_proportions) and
            check_data_quantity_constraint(args, edge_servers))

def check_phase_4_feasibility(edge_servers: list[EdgeServer], args):
    print("\nFinal Edge Server and Group Results:")
    total_cost = 0
    for edge_server in edge_servers:
        print(f"\nEdge Server {edge_server.id}:")
        print(f"Total devices: {len(edge_server.devices)}")
        print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
        print(f"Data class distribution: {edge_server.get_data_class_list(args)}")
        
        print("\nGroups:")
        total_cost = 0
        for group_idx, group in enumerate(edge_server.group_set):
            print(f"\tGroup {group_idx}:")
            print(f"\tNumber of devices: {len(group)}")
            print("\tDevices:", [d.id for d in group])
            group_cost = cal_group_cost(group, args)
            print(f"\tGroup cost: {group_cost:.2f}")
            total_cost += group_cost
    print(f"\nSystem cost: {total_cost:.2f}")

