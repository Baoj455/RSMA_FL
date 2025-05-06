import numpy as np
import matplotlib.pyplot as plt
import pprint

def init_multi_cell_system(num_devices, num_edge_servers, area_size=1000, cell_radius=300):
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

def get_device_edge_coverage_map(device_positions, distances, cell_radius):
    coverage_info = []

    for dev_id, (dev_pos, dist_list) in enumerate(zip(device_positions, distances)):
        connected_edges = []
        connected_distances = []
        for edge_id, dist in enumerate(dist_list):
            if dist <= cell_radius:
                connected_edges.append(edge_id)
                connected_distances.append(round(dist, 2))

        coverage_info.append({
            "device_id": dev_id,
            "connected_edge_server_ids": connected_edges,
            "distances": connected_distances
        })

    return coverage_info


#===========================Visiualize Testing====================================
# Run the initialization
device_positions, edge_positions, distances = init_multi_cell_system(
    num_devices=10, num_edge_servers=2, area_size=1000, cell_radius=300
)

# Get and print device-edge coverage map
coverage_map = get_device_edge_coverage_map(device_positions, distances, cell_radius=300)
pprint.pprint(coverage_map)

# Plot the system layout
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(*device_positions.T, c='blue', label='Devices')
ax.scatter(*edge_positions.T, c='red', marker='^', s=100, label='Edge Servers')

for (x, y) in edge_positions:
    circle = plt.Circle((x, y), 300, color='red', alpha=0.1)
    ax.add_patch(circle)

ax.set_xlim(0, 1000)
ax.set_ylim(0, 1000)
ax.set_title('Multi-Cell System with Coverage Verification')
ax.legend()
ax.grid(True)
plt.show()
