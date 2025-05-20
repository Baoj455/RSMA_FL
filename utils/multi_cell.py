import numpy as np
import matplotlib.pyplot as plt
import pprint
import math

def init_multi_cell_system(num_devices, num_edge_servers, area_size=1000, cell_radius=300):
    if num_devices <= 0 or num_edge_servers <= 0:
        raise ValueError("Number of devices and edge servers must be positive")
    if area_size <= 0 or cell_radius <= 0:
        raise ValueError("Area size and cell radius must be positive")
    if cell_radius > area_size:
        raise ValueError("Cell radius cannot be larger than area size")

    edge_positions = []
    cell_size = int(np.ceil(np.sqrt(num_edge_servers)))
    step = area_size // cell_size

    count = 0
    for i in range(cell_size):
        for j in range(cell_size):
            if count < num_edge_servers:
                x = i * step + step // 2
                y = j * step + step // 2
                edge_positions.append((x, y))
                count += 1

    edge_positions = np.array(edge_positions)

    device_positions = []
    distances = []
    while len(device_positions) < num_devices:
        x, y = np.random.randint(0, area_size), np.random.randint(0, area_size)
        dists = np.linalg.norm(edge_positions - np.array([x, y]), axis=1)
        if np.any(dists <= cell_radius):
            device_positions.append((x, y))
            distances.append(dists)

    device_positions = np.array(device_positions)
    distances = np.array(distances)

    return device_positions, edge_positions, distances

def get_device_edge_association_map(device_positions, distances, cell_radius):
    association_map = []

    for dev_id, (dev_pos, dist_list) in enumerate(zip(device_positions, distances)):
        connected_edges = []
        connected_distances = []
        for edge_id, dist in enumerate(dist_list):
            if dist <= cell_radius:
                connected_edges.append(edge_id)
                connected_distances.append(round(dist, 2))

        association_map.append({
            "device_id": dev_id,
            "connected_edge_server_ids": connected_edges,
            "distances": connected_distances
        })

    return association_map

def compute_channel_gain(association_map, num_antennas):
    channel_gains = []

    for info in association_map:
        device_gains = []      
        for j in range(len(info['connected_edge_server_ids'])):
            # Shadowing per device-edge pair
            shadowing = 10 ** (np.random.normal(0, 1) / 10)
            # Path loss with correct parentheses
            PL = 10 ** ((50 + 15 * math.log10(info['distances'][j])) / 10)
            loss = PL * shadowing  # Total loss caused by path loss and shadowing
            g_k = np.random.normal(0, 1, num_antennas) + 1j * np.random.normal(0, 1, num_antennas)  # Small-scale fading
            h_k = g_k / loss  # Channel gain
            device_gains.append(h_k)
        channel_gains.append(device_gains)
        info['channel_gains'] = device_gains

    return association_map

def compute_spatial_correlation_table(association_map, num_devices, num_edge_servers):
    """
    Compute spatial correlation tables for each edge server
    Args:
        association_map: Map containing device associations and channel gains
        num_antennas: Number of antennas at each edge server
    Returns:
        List of correlation tables, one per edge server
    """
    # Get number of edge servers by finding max edge server ID
    
    # Initialize correlation tables for each cell
    correlation_tables = []
    for i in range(num_edge_servers):
        # Get devices connected to this edge server
        connected_devices = [info for info in association_map if i in info['connected_edge_server_ids']]
        num_connected = len(connected_devices)
        
        # Create correlation table for this cell
        corr_table = np.zeros((num_devices, num_devices))
        
        # Fill correlation table
        for _, dev1 in enumerate(connected_devices):
            for _, dev2 in enumerate(connected_devices):
                # Get channel gains for this edge server
                gain1_idx = dev1['connected_edge_server_ids'].index(i)
                gain2_idx = dev2['connected_edge_server_ids'].index(i)
                
                gain1 = dev1['channel_gains'][gain1_idx]
                gain2 = dev2['channel_gains'][gain2_idx]

                idx1 = dev1['device_id']
                idx2 = dev2['device_id']
                
                # Compute correlation
                corr_table[idx1, idx2] = compute_spatial_correlation(gain1, gain2)
                
        correlation_tables.append(corr_table)
        
    return correlation_tables

def compute_spatial_correlation(channel_gain_i, channel_gain_j):
    """
    Compute spatial correlation between two channel gains
    Args:
        channel_gain_i: Complex channel gain vector for device i
        channel_gain_j: Complex channel gain vector for device j
    Returns:
        Spatial correlation value between 0 and 1
    """
    numerator = np.abs(np.dot(channel_gain_i.conj(), channel_gain_j))**2
    denominator = np.linalg.norm(channel_gain_i)**2 * np.linalg.norm(channel_gain_j)**2
    
    if denominator == 0:
        return 0
        
    correlation = numerator / denominator
    
    # Ensure correlation is between 0 and 1
    correlation = np.clip(correlation, 0, 1)
    
    return correlation

if __name__ == '__main__':
    # Test parameters
    num_devices = 50
    num_edge_servers = 7
    area_size = 1000
    cell_radius = 300
    num_antennas = 4

    # Run the initialization
    device_positions, edge_positions, distances = init_multi_cell_system(
        num_devices=num_devices, 
        num_edge_servers=num_edge_servers, 
        area_size=area_size, 
        cell_radius=cell_radius
    )

    # Get and print device-edge association map
    association_map = get_device_edge_association_map(device_positions, distances, cell_radius)
    print("\nDevice-Edge Association Map:")
    pprint.pprint(association_map)

    # Compute channel gains
    association_map_with_gains = compute_channel_gain(association_map, num_antennas)
    print("\nChannel Gains for first device:")
    pprint.pprint(association_map_with_gains[0]['channel_gains'])

    # Print correlation tables
    print("\nSpatial Correlation Tables:")
    correlation_tables = compute_spatial_correlation_table(association_map_with_gains, num_devices, num_edge_servers)
    for edge_idx, corr_table in enumerate(correlation_tables):
        print(f"\nEdge Server {edge_idx} Correlation Table:")
        print(corr_table)
        print()

    # Plot the system layout
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot devices and add device IDs as labels
    for device_id, (x, y) in enumerate(device_positions):
        ax.scatter(x, y, c='blue')
        ax.annotate(f'D{device_id}', (x, y), xytext=(5, 5), textcoords='offset points')
    
    # Plot edge servers
    ax.scatter(*edge_positions.T, c='red', marker='^', s=100, label='Edge Servers')

    # Add coverage circles
    for (x, y) in edge_positions:
        circle = plt.Circle((x, y), cell_radius, color='red', alpha=0.1)
        ax.add_patch(circle)

    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_title('Multi-Cell System with Coverage Verification')
    
    # Update legend to include both devices and edge servers
    ax.scatter([], [], c='blue', label='Devices')  # Add devices to legend
    ax.legend()
    ax.grid(True)
    plt.show()
