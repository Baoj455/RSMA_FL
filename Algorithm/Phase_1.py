from utils.device import Device
from utils.edge_server import EdgeServer






def Phase_1(args, devices: list[Device], edge_servers: list[EdgeServer], association_map: list[dict]):
    # 1. Initialize, mark all devices as unseleted and all edge servers as unsatisfied
    edge_servers_satisfied = [False] * len(edge_servers)
    # Find edge server with minimum data quantity from selected devices
    min_data_edge_id = 0
    min_data_quantity = edge_servers[0].get_total_data_quantity()

    for i in range(1, len(edge_servers)):
        current_data_quantity = edge_servers[i].get_total_data_quantity()
        if current_data_quantity < min_data_quantity:
            min_data_quantity = current_data_quantity
            min_data_edge_id = i

    
    return