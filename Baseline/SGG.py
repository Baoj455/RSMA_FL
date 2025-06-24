from utils.edge_server import EdgeServer
from utils.device import Device
import numpy as np
from utils.RSMA import system_update

def SGG(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[np.ndarray], dropout_correlation_table: np.ndarray):
    # 1. Initialize the group set for each edge server
    for edge_server in edge_servers:
        for device in edge_server.devices:
            edge_server.group_set.append([])
            edge_server.add_device(device, len(edge_server.group_set) - 1)
    system_update(edge_servers, args)

    for edge_server in edge_servers:
        for device in edge_server.devices:
            max_SINR = ("-inf", None)
            for idx, group in enumerate(edge_server.group_set):
                






def cal_SINR(device: Device, group: list[Device]):
    



