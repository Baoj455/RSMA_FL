from utils.device import Device
from utils.edge_server import EdgeServer
import numpy as np


def Phase_1_example(args, devices: list[Device], edge_servers: list[EdgeServer], association_map: list[dict], class_proportions: list[float], correlation_tables: list[np.ndarray]):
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

        for j in range(len(class_proportions)):
            if total_data == 0:
                data_class_bias += class_proportions[j]
            elif np.abs(data_class_list[j]/total_data - class_proportions[j]) > args.data_class_threshold:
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
    Phase_1_example(args, devices, edge_servers, association_map, class_proportions, correlation_tables)

def select_device(args, 
                  edge_server_id: int, 
                  edge_servers: list[EdgeServer], 
                  devices: list[Device], 
                  association_map: list[dict], 
                  edge_servers_quantity_satisfied: list[bool],
                  edge_servers_class_satisfied: list[bool],
                  class_proportions: list[float],
                  correlation_tables: list[np.ndarray]):

    # Get all candidate devices and their DCIs
    max_dci = float('-inf')
    selected_device = None

    # get the max and min channel strength for normalization
    max_channel_strength = 0
    min_channel_strength = float('inf')
    for device in devices:
        if edge_server_id in device.connected_edge_server_ids:
            max_channel_strength = max(max_channel_strength, device.channel_gain_abs[edge_server_id])
            min_channel_strength = min(min_channel_strength, device.channel_gain_abs[edge_server_id])


    
    for device in devices:
        if device.selected == -1 and edge_server_id in device.connected_edge_server_ids:
            dci = DCI(args, device, edge_servers[edge_server_id], len(class_proportions), class_proportions, correlation_tables, max_channel_strength, min_channel_strength)
            if dci > max_dci:
                max_dci = dci
                selected_device = device
    
    if selected_device is None:
        raise ValueError("No feasible solution found in edge server", edge_server_id)

    edge_servers[edge_server_id].add_device(selected_device)
    selected_device.selected = edge_server_id
           
    # check data class constraint
    check_data_class_constraint(args, edge_server_id, edge_servers, class_proportions, edge_servers_class_satisfied)

    # check data quantity constraint
    check_data_quantity_constraint(args, edge_server_id, edge_servers, edge_servers_quantity_satisfied)

    # check data balance
    balance_server_id = check_data_balance(args, edge_server_id, edge_servers)

    while balance_server_id != -1:
        select_device(args, balance_server_id, edge_servers, devices, association_map, edge_servers_quantity_satisfied, edge_servers_class_satisfied, class_proportions, correlation_tables)
        balance_server_id = check_data_balance(args, edge_server_id, edge_servers)

    return

def DCI(args, device: Device, edge_server: EdgeServer, 
        num_classes: int, 
        class_proportions: list[float], 
        correlation_tables: list[np.ndarray],
        max_channel_strength: float,
        min_channel_strength: float) -> float:
    
    data_quantity_device = device.data_quantity

    data_class_bias = 0

    for i in range(num_classes):
        # Calculate total data for this class after adding device
        total_class_data = device.data_class_list[i] + edge_server.get_data_class_list(args)[i]
        total_data = data_quantity_device + edge_server.get_total_data_quantity()

        if total_data == 0:
            data_class_bias += class_proportions[i]
        elif np.abs(total_class_data/total_data - class_proportions[i]) > args.data_class_threshold:
            data_class_bias += np.abs(total_class_data/total_data - class_proportions[i])

    data_class_bias = data_class_bias / num_classes


    if len(edge_server.devices) == 0:
        average_correlation = 1
    else:
        average_correlation = 0
        for i in edge_server.devices:
            if i.id == device.id:
                raise ValueError("Device id should not be in the edge server")
            average_correlation += correlation_tables[edge_server.id][i.id][device.id]
        average_correlation = average_correlation / len(edge_server.devices)

    normalized_channel_strength = (device.channel_gain_abs[edge_server.id] - min_channel_strength) / (max_channel_strength - min_channel_strength)


    # print(f"Data class bias: {data_class_bias}")
    # print(f"Average correlation: {average_correlation}")
    # print(f"Normalized channel strength: {normalized_channel_strength}")
    # print(f"DCI: {data_class_bias * average_correlation * normalized_channel_strength}")

    return (1 - data_class_bias) * average_correlation * normalized_channel_strength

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

def check_phase_1_example_feasibility(args, edge_servers: list[EdgeServer], class_proportions: list[float]):
    # Print results
    print("\nPhase 1 Device Selection Results:")
    for i, edge_server in enumerate(edge_servers):
        data_dist = edge_server.get_data_class_list(args)
        total = sum(data_dist)
        
        # Check if all class proportions meet threshold
        feasible = True
        if total > 0:
            for label, count in enumerate(data_dist):
                proportion = count / total
                if abs(proportion - class_proportions[label]) > args.data_class_threshold:
                    feasible = False
                    break
        else:
            feasible = False
            raise ValueError("Total data quantity is 0")
            
        print(f"\nEdge Server {i}:")
        if feasible:
            print("Status: FEASIBLE")
        else:
            print("Status: NOT FEASIBLE")
        print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
        print("Selected devices:", [device.id for device in edge_server.devices])
        print("Selected devices number:", len(edge_server.devices))



    
            









