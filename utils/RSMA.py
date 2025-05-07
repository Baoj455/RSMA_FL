import numpy as np
from channel import *
from config import *


def pvt_precoder(Device): # MRT precoder design 先不用
    precoder = np.conjugate(Device.gain)
    norm_factor = np.sqrt(Device.pvt_pow) / np.linalg.norm(precoder)
    precoder = precoder * norm_factor
    Device.pvt_precoder = precoder

def cmn_precoder(cluster):
    avg_gain = 0
    for _, i in enumerate(cluster):
        avg_gain += i.gain
    avg_gain = avg_gain / len(cluster)
    precoder = np.conjugate(avg_gain)
    norm_factor = np.sqrt(cluster[0].cmn_pow) / np.linalg.norm(precoder)
    precoder = precoder * norm_factor
    return precoder 


def cal_sig_power(gain, precoder):
    power = np.linalg.norm(np.dot(gain, precoder)) ** 2
    return power

def cal_pvt_rate(Device, cluster_set, noise = 3.98e-21):
    received_power = cal_sig_power(Device.gain, Device.pvt_precoder)
    interference = 0
    cluster_index = Device.cluster_idx
    for i in cluster_set[cluster_index]:
        if i.index != Device.index:
            interference += cal_sig_power(Device.gain, i.pvt_precoder)
    SINR = received_power / (interference + noise)
    Device.pvt_rate = rate_mapping(SINR)

def cal_cmn_rate(cluster_set, noise = 3.98e-21):
    SINRs = []
    for i in cluster_set:
        received_power = cal_sig_power(i.gain, i.cmn_precoder)
        interference = 0
        for j in cluster_set:
            interference += cal_sig_power(i.gain, j.pvt_precoder)
        SINR = received_power / (interference + noise)
        SINRs.append(SINR)
    min_SINR = min(SINRs)
    cmn_rate = rate_mapping(min_SINR)
    return cmn_rate

def power_allocation(cluster_set, total_power_budget = powerBS):
    total_devices = sum(len(sublist) for sublist in cluster_set)
    for _, j in enumerate(cluster_set):
        if len(j) == 1:
            j[0].pvt_pow = (total_power_budget / total_devices)
        else:    
            for _, i in enumerate(j):
                i.pvt_pow = (total_power_budget / total_devices) * config['pvt_ratio']
                i.cmn_pow = (total_power_budget / total_devices) * config['cmn_ratio'] * len(j)

def update_transmission_rate(cluster_set):
    # power allocation
    power_allocation(cluster_set)
    # precoder design
    # Put all channel into a big matrix H for Zero-forcing
    for _, j in enumerate(cluster_set):
        if not j:
            break
        H = []
        for _, i in enumerate(j):
            H.append(i.gain)
        # Construct precoder matrix
        P = zero_forcing_precoder(H)
    # for _, j in enumerate(cluster_set):
        for idx, i in enumerate(j):
            pvt_precoder = P[idx]
            norm_factor = np.sqrt(i.pvt_pow) / np.linalg.norm(pvt_precoder)
            i.pvt_precoder = pvt_precoder * norm_factor
            # P.pop(0)
            i.cmn_precoder = cmn_precoder(cluster_set[i.cluster_idx])
    # Calculate the data rate
    for _, j in enumerate(cluster_set):
        for _, i in enumerate(j):
            cal_pvt_rate(i, cluster_set)
            i.cmn_rate = cal_cmn_rate(j)

def zero_forcing_precoder(H):
    # H: 通道矩陣 (nparray([]), nparray([]), ...)，每個用戶的通道增益向量
    num_users = len(H)  # 用戶數
    Nt = H[0].shape[0]  # 發送天線數

    # 初始化矩陣 H_matrix，將每個用戶的通道增益向量組合成矩陣 (K x Nt)
    H_matrix = np.zeros((num_users, Nt), dtype=complex)
    for i in range(num_users):
        H_matrix[i, :] = H[i]  # 將每個用戶的通道向量直接分配到矩陣中

    # 計算 Zero-Forcing precoder
    HH_inv = np.linalg.inv(H_matrix @ np.conjugate(H_matrix.T))  # 計算 (H H^H)^-1
    P_zf = np.conjugate(H_matrix.T) @ HH_inv  # 計算 H^H (H H^H)^-1

    # 返回 precoder 矩陣的格式為 [nparray([]), nparray([]), ...]
    P_zf = [P_zf[:, i] for i in range(P_zf.shape[1])]

    return P_zf

# def mmse_precoder_mu_miso_no_vstack(H, noise_power):
#     # H: 通道矩陣 (2 x 2), 每個用戶有一個通道增益向量 (2,)
#     # noise_power: 噪聲功率（標量）

#     # 初始化矩陣，維度 [K x Nt]
#     Nt = H[0].shape[0]  # 發送天線數
#     K = len(H)  # 用戶數

#     # 直接構建 H_matrix 矩陣，不使用 vstack
#     H_matrix = np.zeros((K, Nt), dtype=complex)
#     for i in range(K):
#         H_matrix[i, :] = H[i]  # 將每個用戶的通道向量直接分配到矩陣中
#     print(H_matrix)
#     # 計算 MMSE precoder
#     HH = np.conjugate(H_matrix.T) @ H_matrix  # H^H * H
#     I = np.eye(Nt)  # 單位矩陣
#     P_mmse = np.linalg.inv(HH + noise_power * I) @ np.conjugate(H_matrix.T)

#     # 返回 precoder 矩陣的格式為 [nparray([]), nparray([]), ...]
#     P_mmse_formatted = [P_mmse[:, i] for i in range(P_mmse.shape[1])]

#     return P_mmse_formatted
# P = mmse_precoder_mu_miso_no_vstack(H, 0)
# print(P)

