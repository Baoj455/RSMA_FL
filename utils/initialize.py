from edge_server import EdgeServer
from multi_cell import init_multi_cell_system, get_device_edge_coverage_map


def initialize_edge_servers(num_edge_servers):
    return [EdgeServer(server_id = i) for i in range(num_edge_servers)]


def initialize_system(num_devices, num_edge_servers, cell_radius):
    device_position, edge_server_position, distances = init_multi_cell_system(
                                                    num_devices = num_devices,
                                                    num_edge_servers = num_edge_servers,
                                                    area_size = 1000,
                                                    cell_radius = cell_radius)


    association_map = get_device_edge_coverage_map(device_positions = device_position,
                                                distances = distances,
                                                cell_radius = cell_radius)
    
    return association_map

