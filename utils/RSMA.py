import numpy as np
from options import args_parser
from edge_server import EdgeServer
from device import Device

# def calculate_pvt_precoder(device: Device): # MRT precoder design 先不用
#     # Calculate conjugate of channel gain for Maximum Ratio Transmission (MRT)
#     precoder = np.conjugate(device.channel_gain)
    
#     # Normalize precoder based on allocated private power
#     norm_factor = np.sqrt(device.pvt_pow) / np.linalg.norm(precoder)

#     device.pvt_precoder = precoder * norm_factor
    

def calculate_cmn_precoder(device: Device, edge_server: EdgeServer, args):
    # Get the group index
    group_index = device.group_idx

    # Get the group's devices
    devices = edge_server.group_set[group_index]
    if not devices:
        raise ValueError("No devices found in the edge server")
    
    # Calculate average channel gain across all devices in the group
    avg_gain = sum(d.channel_gain[d.connected_edge_server_ids.index(edge_server.id)] for d in devices) / np.sqrt(len(devices) * args.num_antennas)
    
    # Calculate conjugate of average gain for Maximum Ratio Transmission
    precoder = np.conjugate(avg_gain)
    
    # Normalize precoder based on allocated common power
    norm_factor = np.sqrt(device.cmn_pow) / np.linalg.norm(precoder)
    
    device.cmn_precoder = precoder * norm_factor


def cal_sig_power(channel_gain, precoder):
    power = np.linalg.norm(np.dot(channel_gain, precoder)) ** 2
    return power

def cal_pvt_rate(device: Device, edge_server: EdgeServer, edge_servers: list[EdgeServer], args):
    try:
        # Get channel gain for current edge server
        edge_idx = device.connected_edge_server_ids.index(edge_server.id)
        device_gain = device.channel_gain[edge_idx]
        received_power = cal_sig_power(device_gain, device.pvt_precoder)
        
        # Calculate intra-cell interference
        intra_cell_interference = 0
        if device.group_idx in edge_server.group_set:
            for d in edge_server.group_set[device.group_idx]:
                if d.id != device.id:
                    intra_cell_interference += cal_sig_power(device_gain, d.pvt_precoder)

        # Calculate inter-cell interference
        inter_cell_interference = 0
        interference_set = [e for e in edge_servers if e.id != edge_server.id and e.id in device.connected_edge_server_ids]
        for e in interference_set:
            if device.group_idx in e.group_set:
                for d in e.group_set[device.group_idx]:
                    # Use channel gain between interfering device and current edge server
                    e_edge_idx = device.connected_edge_server_ids.index(e.id)
                    inter_cell_interference += cal_sig_power(device.channel_gain[e_edge_idx], d.pvt_precoder)

        # Calculate SINR with safety check
        denominator = intra_cell_interference + inter_cell_interference + args.noise_power
        if denominator == 0:
            SINR = float('inf')
        else:
            SINR = received_power / denominator
            
        device.pvt_rate = rate_mapping(SINR)
        
    except (ValueError, KeyError, IndexError) as e:
        print(f"Error calculating private rate for device {device.id}: {str(e)}")
        device.pvt_rate = 0  # Set a default value in case of error

def cal_cmn_rate(device: Device, edge_server: EdgeServer, edge_servers: list[EdgeServer], args): 
    try:
        # Get channel gain for current edge server
        edge_idx = device.connected_edge_server_ids.index(edge_server.id)
        device_gain = device.channel_gain[edge_idx]
        received_power = cal_sig_power(device_gain, device.cmn_precoder)

        # Calculate intra-cell interference
        intra_cell_interference = 0
        if device.group_idx in edge_server.group_set:
            for d in edge_server.group_set[device.group_idx]:
                intra_cell_interference += cal_sig_power(device_gain, d.pvt_precoder)

        # Calculate inter-cell interference
        inter_cell_interference = 0
        interference_set = [e for e in edge_servers if e.id != edge_server.id and e.id in device.connected_edge_server_ids]
        for e in interference_set:
            if device.group_idx in e.group_set:
                for d in e.group_set[device.group_idx]:
                    # Use channel gain between interfering device and current edge server
                    e_edge_idx = device.connected_edge_server_ids.index(e.id)
                    inter_cell_interference += cal_sig_power(device.channel_gain[e_edge_idx], d.pvt_precoder)

        # Calculate SINR with safety check
        denominator = intra_cell_interference + inter_cell_interference + args.noise_power
        if denominator == 0:
            SINR = float('inf')
        else:
            SINR = received_power / denominator

        device.cmn_rate = rate_mapping(SINR)
        return device.cmn_rate

    except (ValueError, KeyError, IndexError) as e:
        print(f"Error calculating common rate for device {device.id}: {str(e)}")
        device.cmn_rate = 0  # Set a default value in case of error
        return device.cmn_rate

def power_allocation(edge_servers: list[EdgeServer], args):
    total_devices = sum(len(edge_server.devices) for edge_server in edge_servers)
    total_power_per_device = args.total_power_budget / total_devices
    
    for edge_server in edge_servers:
        devices = edge_server.devices
        if len(devices) == 1:
            # Single device case - no RSMA needed
            devices[0].pvt_pow = total_power_per_device
            devices[0].cmn_pow = 0
        else:
            # Multiple devices case - RSMA
            group_power = total_power_per_device * len(devices)
            group_cmn_power = group_power * args.power_ratio
            group_pvt_power = group_power - group_cmn_power
            for device in devices:
                # Normalize power allocation within group
                device.pvt_pow = group_pvt_power / len(devices)
                device.cmn_pow = group_cmn_power

def update_group_transmission_rate(edge_server: EdgeServer, edge_servers: list[EdgeServer], args):
    # power allocation
    power_allocation(edge_servers, args)

    # precoder design
    # Put all channel into a big matrix H for Zero-forcing
    for group in edge_server.group_set:
        H = []
        for device in group:
            H.append(device.channel_gain[device.connected_edge_server_ids.index(edge_server.id)])

        # Construct precoder matrix
        P = zero_forcing_precoder(H)
        cmn_rate = []
        for idx, device in enumerate(group):
            
            pvt_precoder = P[idx]
            norm_factor = np.sqrt(device.pvt_pow) / np.linalg.norm(pvt_precoder)
            device.pvt_precoder = pvt_precoder * norm_factor
            device.cmn_precoder = calculate_cmn_precoder(device, edge_server, args)
            device.pvt_rate = cal_pvt_rate(device, edge_server, edge_servers, args)
            cmn_rate.append(cal_cmn_rate(device, edge_server, edge_servers, args))

        for device in group:
            device.cmn_rate = min(cmn_rate)
    

    

def zero_forcing_precoder(H):
    # H: Channel matrix (nparray([]), nparray([]), ...), each array represents a user's channel gain vector
    num_users = len(H)  # Number of users
    Nt = H[0].shape[0]  # Number of transmit antennas

    # Initialize H_matrix, combine each user's channel gain vector into a matrix (K x Nt)
    H_matrix = np.zeros((num_users, Nt), dtype=complex)
    for i in range(num_users):
        H_matrix[i, :] = H[i]  # Assign each user's channel vector to the matrix

    # Calculate Zero-Forcing precoder
    try:
        HH_inv = np.linalg.inv(H_matrix @ np.conjugate(H_matrix.T))  # Calculate (H H^H)^-1
        P_zf = np.conjugate(H_matrix.T) @ HH_inv  # Calculate H^H (H H^H)^-1
    except np.linalg.LinAlgError:
        # Handle singular matrix case
        print("Warning: Channel matrix is singular, using pseudo-inverse")
        P_zf = np.conjugate(H_matrix.T) @ np.linalg.pinv(H_matrix @ np.conjugate(H_matrix.T))

    # Return precoder matrix in the format [nparray([]), nparray([]), ...]
    P_zf = [P_zf[:, i] for i in range(P_zf.shape[1])]

    return P_zf

if __name__ == "__main__":
    # Test case setup
    num_devices = 3
    num_antennas = 4
    args = args_parser()
    power = 1
    # Generate random channel gains for testing
    np.random.seed(0)
    H = [np.random.randn(num_antennas) + 1j*np.random.randn(num_antennas) for _ in range(num_devices)]
    
    # Calculate private precoders using zero-forcing
    private_precoders = zero_forcing_precoder(H)
    
    # Calculate common precoder (pointing in direction of channel mean)
    avg_gain = sum(gain for gain in H) / np.sqrt(len(H) * args.num_antennas)
    
    # Calculate conjugate of average gain for Maximum Ratio Transmission
    precoder = np.conjugate(avg_gain)
    
    # Normalize precoder based on allocated common power
    norm_factor = np.sqrt(power) / np.linalg.norm(precoder)

    common_precoder_previous = precoder * norm_factor

    common_precoder = avg_gain * norm_factor
    
    print("Channel gains:")
    for i, h in enumerate(H):
        print(f"Device {i}: {h}")
    
    # Calculate received signal powers
    print("\nReceived signal powers:")
    for i in range(num_devices):
        private_power = cal_sig_power(H[i], private_precoders[i])
        common_power_previous = cal_sig_power(H[i], common_precoder_previous)
        common_power = cal_sig_power(H[i], common_precoder)
        print(f"Device {i}:")
        print(f"  Private signal power: {private_power:.4f}")
        print(f"  Common signal power previous: {common_power_previous:.4f}")
        print(f"  Common signal power: {common_power:.4f}")

