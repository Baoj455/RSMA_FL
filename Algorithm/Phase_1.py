from utils.device import Device
from utils.edge_server import EdgeServer
import numpy as np


def Phase_1(args, devices: list[Device], edge_servers: list[EdgeServer], association_map: list[dict], class_proportions: list[float], correlation_tables: list[np.ndarray]):
    # 1. Initialize, mark all devices as unseleted and all edge servers as unsatisfied
    edge_servers_satisfied = [False] * len(edge_servers)

    while not all(edge_servers_satisfied):
        # 2. Find edge server with minimum data quantity from selected devices
        min_data_edge_server_id = 0
        min_data_quantity = edge_servers[0].get_total_data_quantity()

        for i in range(1, len(edge_servers)):
            current_data_quantity = edge_servers[i].get_total_data_quantity()
            if current_data_quantity < min_data_quantity:
                min_data_quantity = current_data_quantity
                min_data_edge_server_id = i

        # 3. Select device for the edge server
        select_device(args, min_data_edge_server_id, edge_servers, devices, association_map, edge_servers_satisfied, class_proportions, correlation_tables)

    # 4. If all edge servers are satisfied, return  
    return


def DCI(args, device: Device, edge_server: EdgeServer, 
        num_classes: int, 
        class_proportions: list[float], 
        correlation_tables: list[np.ndarray]) -> float:
    
    data_quantity_device = device.data_quantity

    psi = 0

    print(device.data_class_list)
    print(edge_server.get_data_class_list(args))
    print(num_classes)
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


    dci = (psi + average_correlation) * np.log10(1 / np.linalg.norm(device.channel_gain)**2)

    return dci

def select_device(args, 
                  edge_server_id: int, 
                  edge_servers: list[EdgeServer], 
                  devices: list[Device], 
                  association_map: list[dict], 
                  edge_servers_satisfied: list[bool],
                  class_proportions: list[float],
                  correlation_tables: list[np.ndarray]):

    # Calculate DCI for all unselected devices and sort
    unselected_devices = [(device, DCI(args, device, edge_servers[edge_server_id], len(class_proportions), class_proportions, correlation_tables)) 
                        for device in devices if device.selected == -1]
    
    if not unselected_devices:
        return
        
    unselected_devices.sort(key=lambda x: x[1])  # Sort by DCI value
    
    # Find device with minimum DCI that satisfies data quantity constraint
    for device, _ in unselected_devices:
        new_data_quantity = edge_servers[edge_server_id].get_total_data_quantity() + device.data_quantity
        balance_server_id = check_data_balance(args, new_data_quantity, edge_server_id, edge_servers)
        
        if balance_server_id == -1:
            edge_servers[edge_server_id].add_device(device)
            device.selected = edge_server_id
            check_data_quantity_constraint(args, edge_server_id, edge_servers, edge_servers_satisfied)
            
            if check_data_class_constraint(args, edge_servers[edge_server_id], class_proportions):
                return
            else:
                select_device(args, edge_server_id, edge_servers, devices, association_map, edge_servers_satisfied, class_proportions, correlation_tables)
                return
            
        elif balance_server_id == edge_server_id:
            edge_servers[edge_server_id].add_device(device)
            device.selected = edge_server_id
            select_device(args, edge_server_id, edge_servers, devices, association_map, edge_servers_satisfied, class_proportions, correlation_tables)
            return
        else:
            select_device(args, balance_server_id, edge_servers, devices, association_map, edge_servers_satisfied, class_proportions, correlation_tables)
            return
            
    return 


def check_data_balance(args, new_data_quantity: int, edge_server_id: int, edge_servers: list[EdgeServer]):
    for i in range(len(edge_servers)):
        if i == edge_server_id:
            continue
        if new_data_quantity - edge_servers[i].get_total_data_quantity() > args.data_balance_threshold:
            return i
        if new_data_quantity - edge_servers[i].get_total_data_quantity() < -args.data_balance_threshold:
            return edge_server_id

    return -1

def check_data_class_constraint(args, edge_server: EdgeServer, class_proportions: list[float]):
    data_class_list = edge_server.get_data_class_list(args)
    total_data = edge_server.get_total_data_quantity()
    
    if total_data == 0:
        return False
    
    for i in range(len(class_proportions)):
        if abs(data_class_list[i]/total_data - class_proportions[i]) > args.data_class_threshold:
            return False
    return True


def check_data_quantity_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer], edge_servers_satisfied: list[bool]):
    if edge_servers[edge_server_id].get_total_data_quantity() >= args.data_quantity_threshold:
        edge_servers_satisfied[edge_server_id] = True
    return
