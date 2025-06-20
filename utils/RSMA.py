import numpy as np
from utils.options import args_parser
from utils.edge_server import EdgeServer
from utils.device import Device
from utils.dropout import update_group_cmn_pvt_part

# def calculate_pvt_precoder(device: Device): # MRT precoder design 先不用
#     # Calculate conjugate of channel gain for Maximum Ratio Transmission (MRT)
#     precoder = np.conjugate(device.channel_gain)
    
#     # Normalize precoder based on allocated private power
#     norm_factor = np.sqrt(device.pvt_pow) / np.linalg.norm(precoder)

#     device.pvt_precoder = precoder * norm_factor
    

def calculate_cmn_precoder_SVD(device: Device, edge_server: EdgeServer, args):
    # Get the group index
    group_index = device.group_idx

    # Get the group's devices
    devices = edge_server.group_set[group_index]
    if not devices:
        raise ValueError("No devices found in the edge server")
    
    # Construct channel matrix H
    H = []
    for d in devices:
        H.append(d.channel_gain[edge_server.id])
    H = np.array(H)  # Shape: (num_devices, num_antennas)
    
    # Calculate SVD
    _, _, V = np.linalg.svd(H)
    
    # Get first N_common singular vectors
    v1 = V.conj().T[:, 0]  # Using first right singular vector as common precoder
    
    # Normalize precoder based on allocated common power
    norm_factor = np.sqrt(device.cmn_pow) / np.linalg.norm(v1)
    common_precoder = v1 * norm_factor
    
    device.cmn_precoder = common_precoder  # Store precoder in device
    return common_precoder

def calculate_cmn_precoder(devices: list[Device], edge_server: EdgeServer, args):
    if not devices:
        raise ValueError("No devices found in the edge server")
    
    # Calculate average channel gain across all devices in the group
    avg_channel_gain = 1 / np.sqrt(len(devices) * args.num_antennas) * sum(d.channel_gain[edge_server.id] for d in devices)
    
    # Normalize the precoder
    common_precoder = avg_channel_gain / np.linalg.norm(avg_channel_gain)

    return common_precoder


def cal_sig_power(channel_gain, precoder):
    if precoder is None:
        return 0

    # Calculate received signal power: |h^H * p|^2
    power = np.abs(np.vdot(channel_gain, precoder)) ** 2
    return power

def cal_pvt_rate(device: Device, edge_server: EdgeServer, edge_servers: list[EdgeServer], args):
    # Get channel gain for current edge server
    device_gain = device.channel_gain[edge_server.id]
    
    # Calculate desired signal power
    received_power = cal_sig_power(device_gain, device.pvt_precoder)
    
    # Calculate intra-cell interference from other devices in same group
    intra_cell_interference = 0
    for d in edge_server.group_set[device.group_idx]:
        if d.id != device.id:
            intra_cell_interference += cal_sig_power(device_gain, d.pvt_precoder)
    # print(f"Device {device.id} private interference: {intra_cell_interference}")
    
    # Calculate inter-cell interference from other edge servers
    inter_cell_interference = 0
    interference_set = [e for e in edge_servers if e.id != edge_server.id and e.id in device.connected_edge_server_ids]
    for e in interference_set:
        if device.group_idx in e.group_set:
            for d in e.group_set[device.group_idx]:
                inter_cell_interference += cal_sig_power(device.channel_gain[e.id], d.pvt_precoder)
    
    # Calculate SINR
    total_interference = intra_cell_interference + inter_cell_interference + args.noise_power
    if total_interference == 0:
        SINR = float('inf')
    else:
        SINR = received_power / total_interference
    
    return np.log2(1 + SINR)

def cal_cmn_rate(device: Device, edge_server: EdgeServer, edge_servers: list[EdgeServer], args): 
    # Get channel gain for current edge server
    device_gain = device.channel_gain[edge_server.id]

    # Calculate common signal power
    received_power = cal_sig_power(device_gain, device.cmn_precoder)
    
    # Calculate interference from private streams
    intra_cell_interference = 0
    for d in edge_server.group_set[device.group_idx]:
        intra_cell_interference += cal_sig_power(device_gain, d.pvt_precoder)
    # print(f"Device {device.id} private interference: {intra_cell_interference}")

    # Calculate inter-cell interference
    inter_cell_interference = 0
    interference_set = [e for e in edge_servers if e.id != edge_server.id and e.id in device.connected_edge_server_ids]
    for e in interference_set:
        if device.group_idx in e.group_set:
            for d in e.group_set[device.group_idx]:
                inter_cell_interference += cal_sig_power(device.channel_gain[e.id], d.pvt_precoder)
    
    # Calculate SINR
    total_interference = intra_cell_interference + inter_cell_interference + args.noise_power
    if total_interference == 0:
        SINR = float('inf')
    else:
        SINR = received_power / total_interference
    
    device.cmn_rate = np.log2(1 + SINR)
    return device.cmn_rate

def power_allocation(edge_servers: list[EdgeServer], args):
    # power allocation for all edge servers
    for edge_server in edge_servers:
        total_devices = len(edge_server.devices)
        power_per_device = args.total_power_budget / total_devices
    
        for group in edge_server.group_set:
            if len(group) == 1:
                    # Single device case - allocate all power to private stream
                    device = group[0]
                    device.pvt_pow = power_per_device
                    device.cmn_pow = 0
            else:
                # Multiple devices case - split power between common and private streams
                group_power = power_per_device * len(group)
                
                # Allocate power to common stream based on power ratio
                common_power = group_power * args.power_ratio
                
                # Allocate remaining power equally among private streams
                private_power_per_device = (group_power - common_power) / len(group)
                
                for device in group:
                    device.pvt_pow = private_power_per_device
                    device.cmn_pow = common_power  # All devices in group share common power


    

def update_server_transmission_rate(edge_server: EdgeServer, edge_servers: list[EdgeServer], args):
    # Put all channel into a big matrix H for Zero-forcing
    for group in edge_server.group_set:
        H = []
        for device in group:
            H.append(device.channel_gain[edge_server.id])

        # Private precoder design
        P = zero_forcing_precoder(H) # shape = (num_devices, num_antennas)
        P_normalized = []
        for i in range(len(P)):
            P_normalized.append(P[i] / np.linalg.norm(P[i]))
        
        # Common precoder design
        normalized_cmn_precoder = calculate_cmn_precoder(group, edge_server, args)

        # Assign precoders to devices
        for idx, device in enumerate(group):
            device.pvt_precoder = np.sqrt(device.pvt_pow) * P_normalized[idx]
            device.cmn_precoder = np.sqrt(device.cmn_pow) * normalized_cmn_precoder

        # Calculate common and private rates
        cmn_rate = []
        for device in group:
            device.pvt_rate = cal_pvt_rate(device, edge_server, edge_servers, args)
            cmn_rate.append(cal_cmn_rate(device, edge_server, edge_servers, args))
        
        # Update common rate - limited by worst user
        min_cmn_rate = min(cmn_rate)
        for device in group:
            device.cmn_rate = min_cmn_rate
    

    

def zero_forcing_precoder(H):
    # H: Channel matrix (nparray([]), nparray([]), ...), each array represents a user's channel gain vector
    num_users = len(H)  # Number of users
    Nt = H[0].shape[0]  # Number of transmit antennas

    # Initialize H_matrix, combine each user's channel gain vector into a matrix (Nt x num_users)
    H_matrix = np.zeros((Nt, num_users), dtype=complex)
    for i in range(num_users):
        H_matrix[:, i] = H[i]  # Assign each user's channel vector to the matrix

    # Calculate Zero-Forcing precoder
    try:
        HH_inv = np.linalg.inv(np.conjugate(H_matrix.T) @ H_matrix)  # Calculate (H^H H)^-1
        P_zf = H_matrix @ HH_inv  # Calculate H (H^H H)^-1
    except np.linalg.LinAlgError:
        # Handle singular matrix case
        print("Warning: Channel matrix is singular, using pseudo-inverse")
        P_zf = H_matrix @ np.linalg.pinv(np.conjugate(H_matrix.T) @ H_matrix) #P_zf.shape: (Nt, num_users)

    # Return precoder matrix in the format [nparray([]), nparray([]), ...]
    P_zf = np.array(P_zf).T # shape = (2,4)
    return P_zf


def system_update(edge_servers: list[EdgeServer], args):
    # Update transmission rate and group parameters
    power_allocation(edge_servers, args)
    for edge_server in edge_servers:
        update_server_transmission_rate(edge_server, edge_servers, args)
        for group in edge_server.group_set:
            update_group_cmn_pvt_part(group)

# def rate_mapping(SINR_linear):
#     """
#     Map SINR to achievable rate based on modulation and coding schemes.
#     Returns rate in bits per second.
#     """
#     if SINR_linear <= 0:
#         return 0.0
    
#     SINR_dB = 10 * np.log10(SINR_linear)
#     print(f"SINR_dB: {SINR_dB}")

#     if SINR_dB < 0:
#         return 1 * 0.5 * 1e6   # BPSK 1/2
#     elif SINR_dB < 3:
#         return 1 * 0.75 * 1e6  # BPSK 3/4
#     elif SINR_dB < 6:
#         return 2 * 0.5 * 1e6   # QPSK 1/2
#     elif SINR_dB < 9:
#         return 2 * 0.75 * 1e6  # QPSK 3/4
#     elif SINR_dB < 12:
#         return 4 * 0.5 * 1e6   # 16QAM 1/2
#     elif SINR_dB < 15:
#         return 4 * 0.75 * 1e6  # 16QAM 3/4
#     elif SINR_dB < 18:
#         return 6 * 2/3 * 1e6   # 64QAM 2/3
#     elif SINR_dB < 21:
#         return 6 * 3/4 * 1e6   # 64QAM 3/4
#     elif SINR_dB < 24:
#         return 8 * 3/4 * 1e6   # 256QAM 3/4
#     else:
#         return 8 * 5/6 * 1e6   # 256QAM 5/6
