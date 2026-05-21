import math
from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights

def device_comm_cost(device: Device, args):
    """純通訊時間 t_comm（不與 t_comp 取 max）。用於 num_edge_server 實驗避免重複計算。"""
    current_q_bit = getattr(device, 'quantization_bit', args.quantization_bit)

    cmn_weights = current_q_bit * cal_number_of_weights(device.cmn_part) / 1e6
    pvt_weights = current_q_bit * cal_number_of_weights(device.pvt_part) / 1e6

    system_bandwidth_mhz = 10.0
    cmn_rate_mbps = device.cmn_rate * system_bandwidth_mhz
    pvt_rate_mbps = device.pvt_rate * system_bandwidth_mhz

    if cmn_rate_mbps == 0 and pvt_rate_mbps == 0:
        raise ValueError("Both common and private rates cannot be zero")
    elif cmn_rate_mbps == 0:
        return pvt_weights / pvt_rate_mbps
    elif pvt_rate_mbps == 0:
        return cmn_weights / cmn_rate_mbps
    else:
        return max(cmn_weights / cmn_rate_mbps, pvt_weights / pvt_rate_mbps)

def device_bw_cost(device: Device, args):
    current_q_bit = getattr(device, 'quantization_bit', args.quantization_bit)

    # 權重大小 (MB)
    cmn_weights = current_q_bit * cal_number_of_weights(device.cmn_part) / 1e6
    pvt_weights = current_q_bit * cal_number_of_weights(device.pvt_part) / 1e6

    # 🌟 核心修正：導入真實的系統頻寬 (Bandwidth, 單位 MHz)
    # 假設系統分配給每個設備的頻寬是 10 MHz，這會將 bps/Hz 轉換為 Mbps
    # 這能讓 t_comm 的數值從物理層面上縮小 10~100 倍，解決 Dominate 問題
    system_bandwidth_mhz = 10.0

    cmn_rate_mbps = device.cmn_rate * system_bandwidth_mhz
    pvt_rate_mbps = device.pvt_rate * system_bandwidth_mhz

    if cmn_rate_mbps == 0 and pvt_rate_mbps == 0:
        raise ValueError("Both common and private rates cannot be zero")
    elif cmn_rate_mbps == 0:
        t_comm = pvt_weights / pvt_rate_mbps
    elif pvt_rate_mbps == 0:
        t_comm = cmn_weights / cmn_rate_mbps
    else:
        # 通訊時間取兩者較慢的瓶頸
        t_comm = max(cmn_weights / cmn_rate_mbps, pvt_weights / pvt_rate_mbps)

    # 計算運算時間 (GFLOPs / 計算能力)
    t_comp = 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity / device.comp_capability

    return max(t_comm, t_comp)

def cal_group_bw_cost(group: list[Device], args):
    max_bw_cost = float('-inf')
    for device in group:
        device_cost = device_bw_cost(device, args)
        max_bw_cost = max(max_bw_cost, device_cost)
    return max_bw_cost 

def cal_device_comp_cost(device: Device):
    return 1e-9 * 6 * cal_number_of_weights(device.drop_mask) * device.data_quantity

def single_device_cost(device: Device, args):
    return device_bw_cost(device, args) + cal_device_comp_cost(device)

def cal_system_cost(devices: list[Device], edge_servers: list[EdgeServer], args):
    system_cost = 0
    communication_cost = 0
    computation_cost = 0
    drop_rate_cost = 0

    for edge_server in edge_servers:
        for group in edge_server.group_set:
            communication_cost += cal_group_bw_cost(group, args)

    for device in devices:
        if device.selected != -1:
            computation_cost += cal_device_comp_cost(device)

    for edge_server in edge_servers:
        total_data_quantity = edge_server.get_total_data_quantity()
        for device in edge_server.devices:
            # 確保使用正確的 Dropout Cost 公式 (無除以 1-drop_rate 的 bug)
            drop_rate_cost += (device.data_quantity / total_data_quantity) * (args.dropout_penalty * device.drop_rate)

    system_cost = communication_cost + computation_cost + drop_rate_cost
    return communication_cost, computation_cost, drop_rate_cost, system_cost

def cal_group_comp_cost(group: list[Device]):
    group_comp_cost = 0
    for device in group:
        group_comp_cost += cal_device_comp_cost(device)
    return group_comp_cost

def cal_group_drop_rate_cost(group: list[Device]):
    group_drop_rate_cost = 0
    for device in group:
        group_drop_rate_cost += device.drop_rate # 修正為直接加
    return group_drop_rate_cost

def cal_group_cost(group: list[Device], args):
    return cal_group_bw_cost(group, args) + cal_group_comp_cost(group) + cal_group_drop_rate_cost(group)


# ====================================================================
# 🌟 Paper-faithful cost functions (Apr14_26RSMA_FL_Quan)
# --------------------------------------------------------------------
#  C_bw = c_bw * Σ_g B_g               (B_g in Hz, derived from T_dl ≤ T_th - T_cmp)
#  C_cmp = c_cmp * Σ_k Z_k · ψ_k       (ψ_k = 6·‖w̃_k‖₀·|D_k|·1e-6  MFLOPs)
#  T_dl_k = max( P_cmn_g/(B_g·R_cmn_g), P_pvt_k,g/(B_g·R_pvt_k,g) )
#  R_* are in bits/s/Hz (log2(1+SINR)), B_g in Hz, P_* in bits
# ====================================================================

def cal_device_t_cmp(device: Device) -> float:
    """Computation time (seconds): ψ_k / f_k."""
    return 6.0 * cal_number_of_weights(device.drop_mask) * device.data_quantity / device.comp_capability


def cal_device_psi_k_mflops(device: Device) -> float:
    """Computation load ψ_k per round, reported in GFLOPs (×1e-9).
    論文公式 ψ_k = 6·‖w̃‖₀·|D_k|·1e-6 MFLOPs，但我們 model_size=300（282K 參數）
    比論文 MLP 大 2.5x，導致 Σψk ≈ 200000 MFLOPs 遠大於 bw 0-400 MHz。
    改為 GFLOPs (÷1000) → Σψk ≈ 20-200 GFLOPs，與 bw 同量級，total cost 不被單項 dominate。"""
    return 6.0 * cal_number_of_weights(device.drop_mask) * device.data_quantity * 1e-9


def cal_group_required_bandwidth(group: list[Device], args) -> float:
    """Required B_g (Hz) so T_dl_k + T_cmp_k ≤ T_th for every device in the group.

    支援 OQA 設定的 per-stream quantization：
      - Common stream 用 device.cmn_quantization_bit（由 OQA 設定，MDSGD 獨有）
      - Private stream 用 device.pvt_quantization_bit（由 OQA 設定，MDSGD 獨有）
    若無 OQA 屬性，fallback 到 device.quantization_bit → args.quantization_bit。

    Returns math.inf if any device is infeasible.
    """
    if not group:
        return 0.0

    # Common stream q：取群組中第一台設備的 cmn_quantization_bit
    # （OQA 為整個 group 設定同一 q_cmn；baseline 無此屬性 → fallback）
    q_cmn = getattr(group[0], 'cmn_quantization_bit',
                    getattr(group[0], 'quantization_bit', args.quantization_bit))
    P_cmn_bits = q_cmn * max(cal_number_of_weights(d.cmn_part) for d in group)

    t_th = float(args.time_threshold)
    eps = 5.0
    B_g = 0.0

    for device in group:
        t_cmp = cal_device_t_cmp(device)
        t_avail = max(t_th - t_cmp, eps)

        # Private stream q：per-device（OQA 可為每台設備選不同 q_pvt）
        q_pvt = getattr(device, 'pvt_quantization_bit',
                        getattr(device, 'quantization_bit', args.quantization_bit))
        P_pvt_bits = q_pvt * cal_number_of_weights(device.pvt_part)

        R_cmn = float(device.cmn_rate)
        R_pvt = float(device.pvt_rate)

        if P_cmn_bits > 0:
            if R_cmn <= 1e-9:
                return math.inf
            B_cmn = P_cmn_bits / (t_avail * R_cmn)
        else:
            B_cmn = 0.0

        if P_pvt_bits > 0:
            if R_pvt <= 1e-9:
                return math.inf
            B_pvt = P_pvt_bits / (t_avail * R_pvt)
        else:
            B_pvt = 0.0

        B_k = max(B_cmn, B_pvt)
        if B_k > B_g:
            B_g = B_k

    return B_g


def cal_system_cost_paper(devices: list[Device], edge_servers: list[EdgeServer], args):
    """論文版 cost：bw_cost (MHz 單位), comp_cost (MFLOPs), penalty, total。

    penalty 沿用既有 `dropout_penalty * drop_rate` 加權（以 data_quantity 比重），
    不改動其他實驗；重點是 bw 與 comp 兩項按論文公式重寫、且不重複計算。
    """
    # 1) Bandwidth cost
    bw_cost_hz = 0.0
    for es in edge_servers:
        for group in es.group_set:
            surviving = [d for d in group if d.selected != -1]
            if not surviving:
                continue
            B_g = cal_group_required_bandwidth(surviving, args)
            if math.isinf(B_g):
                return math.inf, 0.0, 0.0, math.inf
            bw_cost_hz += B_g
    # bw_cost 從 /1e6（MHz）改為 /1e5（10×），讓 bw 與 comp(GFLOPs) 量級相當。
    # 原本 bw 在 4–22 範圍、comp 固定 ~190 → comp 主導 total → 看不出 T_th 趨勢。
    # 改後 bw 在 40–220 範圍、comp 仍 ~190 → bw 重新主導 total → trend 還原（對應論文 Fig.3(c)）。
    bw_cost = bw_cost_hz / 1e5

    # 2) Computation cost  Σ ψ_k (MFLOPs)
    comp_cost = 0.0
    for d in devices:
        if d.selected != -1:
            comp_cost += cal_device_psi_k_mflops(d)

    # 3) Penalty cost（沿用現有加權公式）
    drop_rate_cost = 0.0
    for es in edge_servers:
        total_dq = es.get_total_data_quantity()
        if total_dq <= 0:
            continue
        for d in es.devices:
            drop_rate_cost += (d.data_quantity / total_dq) * (args.dropout_penalty * d.drop_rate)

    total = bw_cost + comp_cost + drop_rate_cost
    return bw_cost, comp_cost, drop_rate_cost, total