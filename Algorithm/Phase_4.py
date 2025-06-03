from utils.edge_server import EdgeServer
from utils.device import Device
from utils.cost import cal_group_cost

def phase_4(edge_servers: list[EdgeServer]):
    edge_servers_done = [False] * len(edge_servers)
    for e in edge_servers:
        devices_done = {device.id: False for device in e.devices}
        while not all(devices_done.values()):
            device_elimination(e, devices_done)
                    



def device_elimination(e: EdgeServer, devices_done: dict[int, bool], args, edge_servers: list[EdgeServer]):
    # Find device with highest data quantity among undone devices
    max_data_quantity = -1
    selected_device = None
    for device in e.devices:
        if not devices_done[device.id] and device.data_quantity > max_data_quantity:
            max_data_quantity = device.data_quantity
            selected_device = device
    
    # Eliminate the selected device
    prev_group_id = selected_device.group_idx if len(e.group_set[selected_device.group_idx]) > 1 else -1
    prev_cost = cal_group_cost(e.group_set, args)
    e.delete_device(selected_device)
    eliminate = True
    # check data constraints
    if not check_data_balance(args, e.id, edge_servers) :
        eliminate = False
    if not check_data_class_constraint(args, e.id, edge_servers, e.class_proportions):
        eliminate = False
    if not check_data_quantity_constraint(args, e.id, edge_servers):
        eliminate = False
    
    if cal_group_cost(e.group_set, args) > prev_cost:
        eliminate = False
    
    if eliminate:
        exchange_device(e, args, edge_servers)
        



def check_data_balance(args, edge_server_id: int, edge_servers: list[EdgeServer]):
    for i in range(len(edge_servers)):
        if i == edge_server_id:
            continue
        if edge_servers[edge_server_id].get_total_data_quantity() - edge_servers[i].get_total_data_quantity() > args.data_balance_threshold:
            return False
        if edge_servers[edge_server_id].get_total_data_quantity() - edge_servers[i].get_total_data_quantity() < -args.data_balance_threshold:
            return False

    return True

def check_data_class_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer], class_proportions: list[float], edge_servers_class_satisfied: list[bool]):
    data_class_list = edge_servers[edge_server_id].get_data_class_list(args)
    total_data = edge_servers[edge_server_id].get_total_data_quantity()
    
    if total_data == 0:
        return False
    
    for i in range(len(class_proportions)):
        if abs(data_class_list[i]/total_data - class_proportions[i]) > args.data_class_threshold:
            return False
        
    return True


def check_data_quantity_constraint(args, edge_server_id: int, edge_servers: list[EdgeServer]):
    if edge_servers[edge_server_id].get_total_data_quantity() >= args.data_quantity_threshold:
        return True
    return False

def exchange_device(e: EdgeServer, args, edge_servers: list[EdgeServer]):


