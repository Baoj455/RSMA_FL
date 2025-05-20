from utils.device import Device
from utils.edge_server import EdgeServer
import numpy as np


def Phase_1(args, devices: list[Device], edge_servers: list[EdgeServer], association_map: list[dict], class_proportions: list[float], correlation_tables: list[np.ndarray]):
    # 1. Initialize, mark all devices as unseleted and all edge servers as unsatisfied
    
    edge_servers_quantity_satisfied = [False] * len(edge_servers)
    edge_servers_class_satisfied = [False] * len(edge_servers)

    for i in range(len(edge_servers)):
        check_data_class_constraint(args, i, edge_servers, class_proportions, edge_servers_class_satisfied)
        check_data_quantity_constraint(args, i, edge_servers, edge_servers_quantity_satisfied)

    # 2. Find the edge server with the highest data class bias
    selected_edge_server_id = -1
    max_data_class_bias = -1
    for i in range(len(edge_servers)):
        if edge_servers_class_satisfied[i]:
            continue
        data_class_list = edge_servers[i].get_data_class_list(args)
        total_data = edge_servers[i].get_total_data_quantity()
        data_class_bias = 0
        
        if total_data == 0:
            # For empty edge servers, bias is sum of target proportions
            data_class_bias = sum(class_proportions)
        else:
            # Calculate absolute deviation from target proportions
            for j in range(len(class_proportions)):
                data_class_bias += np.abs(data_class_list[j]/total_data - class_proportions[j])
                
        if data_class_bias > max_data_class_bias:
            max_data_class_bias = data_class_bias
            selected_edge_server_id = i

    # 3. If all edge servers are satisfied with the data class distribution,
    #  then choose the edge server with the lowest data quantity
    if selected_edge_server_id == -1:
        min_data_quantity = float('inf')
        for i in range(len(edge_servers)):
            if edge_servers_quantity_satisfied[i]:
                continue
            if edge_servers[i].get_total_data_quantity() < min_data_quantity:
                min_data_quantity = edge_servers[i].get_total_data_quantity()
                selected_edge_server_id = i  

    # 4. Select device for the edge server, if selected_edge_server_id is not -1
    if selected_edge_server_id != -1:
        select_device(args, selected_edge_server_id, edge_servers, devices, association_map, edge_servers_quantity_satisfied, edge_servers_class_satisfied, class_proportions, correlation_tables)
    
    # 5. If all edge servers are satisfied, return
    if all(edge_servers_quantity_satisfied) and all(edge_servers_class_satisfied):
        return

    # 6. If not, repeat the process
    Phase_1(args, devices, edge_servers, association_map, class_proportions, correlation_tables)

def select_device(args, 
                  edge_server_id: int, 
                  edge_servers: list[EdgeServer], 
                  devices: list[Device], 
                  association_map: list[dict], 
                  edge_servers_quantity_satisfied: list[bool],
                  edge_servers_class_satisfied: list[bool],
                  class_proportions: list[float],
                  correlation_tables: list[np.ndarray]):

    # Get all eligible devices and their DCIs
    candidate_devices = []
    for device in devices:
        if device.selected == -1 and edge_server_id in device.connected_edge_server_ids:
            dci = DCI(args, device, edge_servers[edge_server_id], len(class_proportions), class_proportions, correlation_tables)
            candidate_devices.append((device, dci))
    
    # Sort by DCI and select device with lowest
    if not candidate_devices:
        print("No feasible solution found in edge server", edge_server_id)
        return
    
    for device, dci in candidate_devices:
        data_class_improvement = 0
        for i in range(len(class_proportions)):
            bias_before = np.abs(edge_servers[edge_server_id].get_data_class_list(args)[i] / edge_servers[edge_server_id].get_total_data_quantity() - class_proportions[i])
            bias_after = np.abs((edge_servers[edge_server_id].get_data_class_list(args)[i] + device.data_class_list[i]) / (edge_servers[edge_server_id].get_total_data_quantity() + device.data_quantity) - class_proportions[i])
            data_class_improvement += bias_before - bias_after

        if data_class_improvement > 0:
            edge_servers[edge_server_id].add_device(device)
            device.selected = edge_server_id

    # check data balance
    balance_server_id = check_data_balance(args, edge_server_id, edge_servers)

    # check data class constraint
    check_data_class_constraint(args, edge_server_id, edge_servers, class_proportions, edge_servers_class_satisfied)

    # check data quantity constraint
    check_data_quantity_constraint(args, edge_server_id, edge_servers, edge_servers_quantity_satisfied)

    if balance_server_id != -1:
        select_device(args, balance_server_id, edge_servers, devices, association_map, edge_servers_quantity_satisfied, edge_servers_class_satisfied, class_proportions, correlation_tables)

    return

def DCI(args, device: Device, edge_server: EdgeServer, 
        num_classes: int, 
        class_proportions: list[float], 
        correlation_tables: list[np.ndarray]) -> float:
    
    data_quantity_device = device.data_quantity

    psi = 0

    for i in range(num_classes):
        delta_i = np.abs( (device.data_class_list[i] + edge_server.get_data_class_list(args)[i]) / (data_quantity_device + edge_server.get_total_data_quantity()) - class_proportions[i])
        if delta_i < args.data_class_threshold:
            delta_i = 0

        psi += delta_i
    
    psi = psi / num_classes

    if len(edge_server.devices) == 0:
        average_correlation = 0
    else:
        average_correlation = 0
        for i in edge_server.devices:
            if i.id == device.id:
                continue
            average_correlation += correlation_tables[edge_server.id][i.id][device.id]
        average_correlation = average_correlation / len(edge_server.devices)

    data_quality = psi + average_correlation
    channel_quality = np.log10(1 / np.linalg.norm(device.channel_gain)**2)
    print(f"Data quality (psi + correlation): {data_quality}")
    print(f"Channel quality (log path loss): {channel_quality}")
    dci = 50 * (psi + average_correlation) + np.log10(1 / np.linalg.norm(device.channel_gain)**2)

    return dci

def check_data_balance(args, edge_server_id: int, edge_servers: list[EdgeServer]):
    for i in range(len(edge_servers)):
        if i == edge_server_id:
            continue
        if edge_servers[edge_server_id].get_total_data_quantity() - edge_servers[i].get_total_data_quantity() > args.data_balance_threshold:
            return i
        if edge_servers[edge_server_id].get_total_data_quantity() - edge_servers[i].get_total_data_quantity() < -args.data_balance_threshold:
            return edge_server_id

    return -1

def check_data_class_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer], class_proportions: list[float], edge_servers_class_satisfied: list[bool]):
    data_class_list = edge_servers[edge_server_id].get_data_class_list(args)
    total_data = edge_servers[edge_server_id].get_total_data_quantity()
    
    if total_data == 0:
        edge_servers_class_satisfied[edge_server_id] = False
        return
    
    for i in range(len(class_proportions)):
        if abs(data_class_list[i]/total_data - class_proportions[i]) > args.data_class_threshold:
            edge_servers_class_satisfied[edge_server_id] = False
            return
    edge_servers_class_satisfied[edge_server_id] = True
    return


def check_data_quantity_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer], edge_servers_quantity_satisfied: list[bool]):
    if edge_servers[edge_server_id].get_total_data_quantity() >= args.data_quantity_threshold:
        edge_servers_quantity_satisfied[edge_server_id] = True
    return
