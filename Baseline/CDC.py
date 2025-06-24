from utils.edge_server import EdgeServer
import numpy as np
from utils.RSMA import system_update

def cal_normalized_channel_gain(channel_gain: np.ndarray, max_strength: float, min_strength: float) -> float:
    """Calculates the normalized channel strength."""
    # Avoid division by zero if all channels have the same strength
    if (max_strength - min_strength) == 0:
        return 1.0
    strength = np.linalg.norm(channel_gain)**2
    return (strength - min_strength) / (max_strength - min_strength)

def find_best_candidate_to_add(group: list, candidates: list, diff_matrix: np.ndarray):
    """Find the best device from candidates to add to the current group."""
    best_candidate = None
    max_score = -1

    for candidate in candidates:
        current_score = sum(diff_matrix[candidate.id, member.id] for member in group)
        
        if current_score > max_score:
            max_score = current_score
            best_candidate = candidate
            
    return best_candidate

def CDC(edge_servers: list[EdgeServer], beta: float, correlation_tables: list[np.ndarray], args):
    """
    Groups devices for multiple 1-layer RSMA systems based on channel difference.
    This is an iterative greedy approach.
    """
    for server in edge_servers:
        if not server.devices:
            continue

        # --- Step 1: Pre-calculation and Initialization ---
        
        # Calculate channel strengths for normalization
        strengths = {dev.id: np.linalg.norm(dev.channel_gain[server.id])**2 for dev in server.devices}
        max_strength = max(strengths.values())
        min_strength = min(strengths.values())

        # Construct the final difference matrix D
        # This matrix combines channel direction similarity and channel strength
        diff_matrix = correlation_tables[server.id].copy()
        for i in server.devices:
            for j in server.devices:
                norm_gain_i = cal_normalized_channel_gain(i.channel_gain[server.id], max_strength, min_strength)
                norm_gain_j = cal_normalized_channel_gain(j.channel_gain[server.id], max_strength, min_strength)
                # D_ij = beta * Similarity + (1-beta) * min(Strength_i, Strength_j)
                diff_matrix[i.id, j.id] = beta * diff_matrix[i.id, j.id] + (1 - beta) * min(norm_gain_i, norm_gain_j)
        
        remaining_devices = server.devices.copy()
        server.group_set = []

        # --- Step 2: Iteratively form groups ---
        while len(remaining_devices) >= 2:
            
            # 2a: Find the best seed pair from the remaining devices
            best_seed_pair = (None, None)
            max_diff = -1
            for i in range(len(remaining_devices)):
                for j in range(i + 1, len(remaining_devices)):
                    dev1 = remaining_devices[i]
                    dev2 = remaining_devices[j]
                    if diff_matrix[dev1.id, dev2.id] > max_diff:
                        max_diff = diff_matrix[dev1.id, dev2.id]
                        best_seed_pair = (dev1, dev2)

            # 2b: Create and grow the new group
            new_group = list(best_seed_pair)
            remaining_devices.remove(best_seed_pair[0])
            remaining_devices.remove(best_seed_pair[1])

            while len(new_group) < args.num_antennas and remaining_devices:
                best_device_to_add = find_best_candidate_to_add(new_group, remaining_devices, diff_matrix)
                if best_device_to_add:
                    new_group.append(best_device_to_add)
                    remaining_devices.remove(best_device_to_add)
            
            # 2c: Finalize the group
            server.group_set.append(new_group)
            for device in new_group:
                device.group_idx = len(server.group_set) - 1

        # --- Step 3: Handle leftovers ---
        if remaining_devices:
            server.group_set.append(list(remaining_devices))
            for device in remaining_devices:
                device.group_idx = len(server.group_set) - 1

    # --- Step 4: Update system based on new groups ---
    system_update(edge_servers, args)
    return True