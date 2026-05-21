from utils.edge_server import EdgeServer
from utils.device import Device
import numpy as np
from utils.RSMA import system_update


def Phase_2_example(args, edge_servers: list[EdgeServer], association_map: list[dict], correlation_tables: list[np.ndarray], dropout_correlation_table: np.ndarray):
    for edge_server in edge_servers:
        # Mark all devices as ungrouped
        for device in edge_server.devices:
            device.group_idx = -1
        ungrouped = set(edge_server.devices)
        edge_server.group_set = []

        while ungrouped:
            # Step 1: Find the ungrouped device with minimal SDCI to all other ungrouped devices
            max_sdci = float('-inf')
            selected_device = None
            for device in ungrouped:
                device_set = [d for d in ungrouped if d != device]
                if not device_set:
                    sdci = 0
                else:
                    sdci = SDCI(args, device, device_set, edge_server, dropout_correlation_table, correlation_tables)
                if sdci > max_sdci:
                    max_sdci = sdci
                    selected_device = device

            # Step 2: Start a new group with this device
            group = [selected_device]
            selected_device.group_idx = len(edge_server.group_set)
            ungrouped.remove(selected_device)

            # Step 3: Add more devices to the group until max_group_size
            while len(group) < args.num_antennas and ungrouped:
                max_sdci = float('-inf')
                next_device = None
                for device in ungrouped:
                    sdci = SDCI(args, device, group, edge_server, dropout_correlation_table, correlation_tables)
                    if sdci > max_sdci:
                        max_sdci = sdci
                        next_device = device
                if next_device is not None:
                    group.append(next_device)
                    next_device.group_idx = len(edge_server.group_set)
                    ungrouped.remove(next_device)
                else:
                    break

            edge_server.group_set.append(group)

    # Update transmission rate and group parameters
    system_update(edge_servers, args)

def SDCI(args, device: Device, device_set: list[Device], edge_server: EdgeServer, dropout_correlation_table: np.ndarray, correlation_tables: list[np.ndarray]):
    if not device_set:
        return 0
    sdci = sum(
        (dropout_correlation_table[device.id, d.id]) * (correlation_tables[edge_server.id][device.id][d.id])
        for d in device_set
    )
    return sdci / len(device_set)


def check_phase_2_example_feasibility(args, edge_servers: list[EdgeServer], correlation_tables: list[np.ndarray]):
    for edge_server in edge_servers:
        print(f"\nEdge Server {edge_server.id} group set:")
        for i, group in enumerate(edge_server.group_set):
            print(f"Group {i}: {[device.id for device in group]}")
            
            # Calculate average spatial correlation within group
            total_correlation = 0
            num_pairs = 0
            for d1_idx, d1 in enumerate(group):
                for d2 in group[d1_idx+1:]:
                    total_correlation += correlation_tables[edge_server.id][d1.id][d2.id]
                    num_pairs += 1
            
            if num_pairs > 0:
                avg_correlation = total_correlation / num_pairs
                print(f"Average spatial correlation in Group {i}: {avg_correlation:.4f}")
            
            if len(group) > args.num_antennas:
                print(f"WARNING: Group {i} exceeds max_group_size of {args.num_antennas}")
            









