from utils.device import Device
from utils.edge_server import EdgeServer
from utils.multi_cell import init_multi_cell_system, get_device_edge_coverage_map
from utils.options import args_parser
from utils.initialize import initialize_edge_servers, initialize_system



args = args_parser()


association_map = initialize_system(args.num_users, args.num_cells, args.cell_radius)
print("System Initialize Success!")
edge_servers = initialize_edge_servers(args.num_cells)
print("Edge Server Initialize Success!")

