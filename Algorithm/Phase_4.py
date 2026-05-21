from utils.device import Device
from utils.edge_server import EdgeServer
from utils.cost import single_device_cost, cal_system_cost_paper, cal_device_t_cmp
from utils.RSMA import system_update

# OQA 候選量化位元（INT4, INT8, FP16, FP32）
_CANDIDATE_BITS = [4, 8, 16, 32]
_OQA_EPS = 5.0        # fallback 傳輸時窗（與 cost.py 一致）
_OQA_ETA_ACC = 1.0    # per-parameter accuracy cost（獨立於 dropout_penalty）
_OQA_C_BW = 1.0       # bandwidth cost weight（搭配 Mbps 單位）
                       # 1.0 → q_cmn=16 q_pvt=8 ← 現在用這個
                       #   配合 cost.py bw scale ×10 後，MDSGD bw ≈ 5（仍遠低於 baseline，
                       #   但不會貼到 0 變一條水平線）
                       # 5.0 → q_cmn=8 q_pvt=4（過度 aggressive，MDSGD bw 趨近 0）
_SYSTEM_BW_MHZ = 10.0 # 系統頻寬 MHz（將 bits/s/Hz 轉換為 Mbps）


def Phase_4(devices: list[Device], edge_servers: list[EdgeServer], class_proportions: list[float], correlation_tables: list[list[float]], args):
    # Mark all the selected devices as undone
    undone_devices = set(device for device in devices if device.selected != -1)


    while undone_devices:
        
        # Find the undone device with the highest cost
        max_cost_device = max(undone_devices, key=lambda x: single_device_cost(x, args))
        # if len(edge_servers[max_cost_device.selected].group_set[max_cost_device.group_idx]) == 1:
        #     print(f"Max cost device {max_cost_device.id} is the only device in the group")
        # print(f"Max cost device {max_cost_device.id} Start")
        #Attempt to eliminate device k
        if eliminated_device(max_cost_device, edge_servers, class_proportions, args):
            # Mark the device as done
            undone_devices.remove(max_cost_device)
            # Update the power allocation and cmn/pvt part
            system_update(edge_servers, args)
            # print(f"Max cost device {max_cost_device.id} eliminated")

            # print("Data quantity of all edge servers:")
            # for es in edge_servers:
            #     print(f"Edge Server {es.id}: {es.get_total_data_quantity()}")


        # If the device cannot be eliminated, attempt to exchange with another device k'
        else:
            # print(f"Max cost device {max_cost_device.id} cannot be eliminated, start to exchange")
            # Filter the devices that are able to be exchange with the max_cost_device (available edge server coverage)
            filtered_devices = check_edge_server_coverage(max_cost_device, devices)
            # Sort all the devices according to the average spatial correlation with the group of max_cost_device
            sorted_devices = check_average_spatial_correlation(max_cost_device, filtered_devices, edge_servers, correlation_tables)
        
            # System_cost before exchange
            _, _, _, system_cost_before = cal_system_cost_paper(devices, edge_servers, args)
            # For each k' in sorted_devices, attempt to exchange with max_cost_device
            for candidate_device in sorted_devices:
                # print(f"Trying to exchange with device {candidate_device.id}")
                
                # If candidate_device is unselected, assign the same dropout rate as max_cost_device
                if candidate_device.selected == -1:
                    # Attempt to exchange with max_cost_device
                    if exchange_with_unselected_device(max_cost_device, candidate_device, system_cost_before, args, edge_servers, devices, class_proportions):
                        break
                else:
                    # If candidate_device is selected, attempt to exchange with max_cost_device
                    if exchange_with_selected_device(max_cost_device, candidate_device, system_cost_before, args, edge_servers, devices, class_proportions):
                        break
                # print(f"Max cost device {max_cost_device.id} cannot be exchanged, try next candidate")
            
            
            # print("Data quantity of all edge servers:")
            # for es in edge_servers:
            #     print(f"Edge Server {es.id}: {es.get_total_data_quantity()}")
            # Mark the max_cost_device as done
            undone_devices.remove(max_cost_device)
            # Update the power allocation and cmn/pvt part
            system_update(edge_servers, args)

    # ── OQA（論文 Phase 3）：device exchange 完成後分配最優量化位元 ──────
    # Phase_4 只有 MDSGD 呼叫，baseline 不會執行此步驟
    _OQA(edge_servers, args)


def _OQA(edge_servers: list[EdgeServer], args):
    """Overlap-aware Quantization Allocation（論文公式 2）。

    論文公式：q = argmin η_acc × |K_g|/q + c_bw × q / (B_g × R_cmn_g)
    其中 B_g × R_cmn_g 是以 Mbps 為單位的吞吐量。

    Common stream：所有 group 成員解碼 → accuracy 損失乘以 |K_g|
    Private stream：只有一台設備解碼 → |K_g|=1

    Per-stream 量化分開儲存：
        device.cmn_quantization_bit  ← common stream 用
        device.pvt_quantization_bit  ← private stream 用
    cost.py 的 cal_group_required_bandwidth 會分別讀取這兩個值。
    """
    for es in edge_servers:
        for group in es.group_set:
            surviving = [d for d in group if d.selected != -1]
            if not surviving:
                continue
            kg = len(surviving)

            # ── Common stream 量化 ──────────────────────────────────────
            # 用群組中最慢的 common rate（瓶頸）
            R_cmn = min(d.cmn_rate for d in surviving)
            # 轉換為 Mbps：bits/s/Hz × 10 MHz = Mbps
            R_cmn_mbps = R_cmn * _SYSTEM_BW_MHZ

            if R_cmn_mbps <= 1e-9:
                q_cmn = 4  # 無 common rate → 預設 INT4
            else:
                best_q, best_cost = 32, float('inf')
                for q in _CANDIDATE_BITS:
                    # accuracy cost 放大 kg 倍（所有成員都受影響）
                    # bandwidth cost 用 Mbps 歸一化 → 與 accuracy cost 量級匹配
                    cost = _OQA_ETA_ACC * kg / q + _OQA_C_BW * q / R_cmn_mbps
                    if cost < best_cost:
                        best_cost, best_q = cost, q
                q_cmn = best_q

            # ── Private stream 量化（per-device）────────────────────────
            for device in surviving:
                device.cmn_quantization_bit = q_cmn  # common stream 用同一個 q_cmn

                R_pvt_mbps = device.pvt_rate * _SYSTEM_BW_MHZ
                if R_pvt_mbps <= 1e-9:
                    device.pvt_quantization_bit = q_cmn
                    device.quantization_bit = q_cmn
                    continue

                best_q, best_cost = 32, float('inf')
                for q in _CANDIDATE_BITS:
                    # private stream：只有 1 台設備受影響（kg=1）
                    cost = _OQA_ETA_ACC / q + _OQA_C_BW * q / R_pvt_mbps
                    if cost < best_cost:
                        best_cost, best_q = cost, q
                device.pvt_quantization_bit = best_q
                # 向後相容：quantization_bit 取兩者最小值
                device.quantization_bit = min(q_cmn, best_q)


def eliminated_device(device: Device, edge_servers: list[EdgeServer], class_proportions: list[float], args):
    edge_server = edge_servers[device.selected]
    group_idx = device.group_idx
    group_length = len(edge_server.group_set[group_idx])

    # remove device from edge server
    edge_server.delete_device(device)

    # check if the data constraint is satisfied
    if not check_data_constraint(edge_servers, class_proportions, args):
        # if not, add the device back to the edge server
        if group_length > 1:
            edge_server.add_device(device, group_idx)
        else:
            edge_server.group_set.append([])
            edge_server.add_device(device, len(edge_server.group_set) - 1)
        return False

    # if the data constraint is satisfied, return True
    return True


def similarity_of_data_class_distribution(device: Device, max_cost_device: Device):
    # Calculate the similarity of data class distribution between device and max_cost_device
    similarity = 0
    for i in range(len(device.data_class_list)):
        similarity += abs(device.data_class_list[i] - max_cost_device.data_class_list[i])
    return similarity

def check_average_spatial_correlation(max_cost_device: Device, filtered_devices: list[Device], edge_servers: list[EdgeServer], correlation_tables: list[list[float]]):
    # Calculate the average spatial correlation between devices within the group of max_cost_device
    edge_server_idx = max_cost_device.selected
    group_devices = [device for device in edge_servers[edge_server_idx].group_set[max_cost_device.group_idx] if device.id != max_cost_device.id]
    group_size = len(group_devices)

    if group_size == 0:
        return filtered_devices
    # Calculate the AvgCor of device k and the group_devices
    max_device_avg_cor = 0
    for device in group_devices:
        max_device_avg_cor += correlation_tables[edge_server_idx][max_cost_device.id][device.id]
    max_device_avg_cor /= group_size



    sorted_devices = []
    # Calculate the AvgCor of device k' and the group_devices
    for device_k in filtered_devices:
        device_avg_cor = 0
        for device in group_devices:
            device_avg_cor += correlation_tables[edge_server_idx][device.id][device_k.id]
        device_avg_cor /= group_size
        if device_avg_cor > max_device_avg_cor:
            sorted_devices.append((device_k, device_avg_cor))
    
    sorted_devices.sort(key=lambda x: x[1], reverse=True)
    return [device for device, _ in sorted_devices]





def check_edge_server_coverage(max_cost_device: Device, devices: list[Device]):
    max_cost_edge_server_idx = max_cost_device.selected
    filtered_devices = []
    for candidate_device in devices:
        if candidate_device.id == max_cost_device.id:
            continue
        # If candidate_device and max_cost_device are in the same group under the same edge server, skip
        if (candidate_device.selected == max_cost_device.selected and
            candidate_device.group_idx == max_cost_device.group_idx):
            continue
        if candidate_device.selected != -1:
            candidate_edge_server_idx = candidate_device.selected
            if (candidate_edge_server_idx in max_cost_device.connected_edge_server_ids and
                max_cost_edge_server_idx in candidate_device.connected_edge_server_ids):
                filtered_devices.append(candidate_device)
        else:
            if max_cost_edge_server_idx in candidate_device.connected_edge_server_ids:
                filtered_devices.append(candidate_device)
    return filtered_devices
    




def exchange_with_unselected_device(max_cost_device: Device, candidate_device: Device, system_cost_before: float, args, edge_servers: list[EdgeServer], devices: list[Device], class_proportions: list[float]):
    # Get the edge server and group index of the max_cost_device
    edge_server = edge_servers[max_cost_device.selected]
    group_idx = max_cost_device.group_idx

    # Update the dropout rate and mask of the candidate_device
    candidate_device.drop_rate = max_cost_device.drop_rate
    candidate_device.drop_mask = candidate_device.different_drop_rate_masks[candidate_device.drop_rate]

    # add candidate_device to the group of the max_cost_device
    edge_server.add_device(candidate_device, group_idx)

    # remove the max_cost_device from the group
    edge_server.delete_device(max_cost_device)

    # update the system and calculate the system_cost after exchange
    system_update(edge_servers, args)
    _, _, _, system_cost_after = cal_system_cost_paper(devices, edge_servers, args)

    # if the system_cost after exchange is less than the system_cost before exchange, return True
    if system_cost_after < system_cost_before and check_data_constraint(edge_servers, class_proportions, args):
        # print(f"Max cost device {max_cost_device.id} exchanged with unselected device {candidate_device.id} successfully")
        return True
    else:
        # If the exchange is not successful, restore the dropout rate and mask of candidate_device
        candidate_device.drop_rate = 0
        candidate_device.drop_mask = candidate_device.different_drop_rate_masks[0]
        # restore the max_cost_device to the group
        edge_server.add_device(max_cost_device, group_idx)
        # remove the candidate_device from the group
        edge_server.delete_device(candidate_device)
        return False
    
def exchange_with_selected_device(max_cost_device: Device, candidate_device: Device, system_cost_before: float, args, edge_servers: list[EdgeServer], devices: list[Device], class_proportions: list[float]):
    # Get the edge server and group index of the max_cost_device
    max_cost_device_edge_server = edge_servers[max_cost_device.selected]
    candidate_device_edge_server = edge_servers[candidate_device.selected]
    max_cost_device_group_idx = max_cost_device.group_idx
    candidate_device_group_idx = candidate_device.group_idx


    # Add to new group
    max_cost_device_edge_server.add_device(candidate_device, max_cost_device_group_idx)
    candidate_device_edge_server.add_device(max_cost_device, candidate_device_group_idx)

    # Delete the devices
    max_cost_device_edge_server.devices.remove(max_cost_device)
    max_cost_device_edge_server.group_set[max_cost_device_group_idx].remove(max_cost_device)
    candidate_device_edge_server.devices.remove(candidate_device)
    candidate_device_edge_server.group_set[candidate_device_group_idx].remove(candidate_device)

    # update the system and calculate the system_cost after exchange
    system_update(edge_servers, args)
    _, _, _, system_cost_after = cal_system_cost_paper(devices, edge_servers, args)

    # if the system_cost after exchange is less than the system_cost before exchange, return True
    if system_cost_after < system_cost_before and check_data_constraint(edge_servers, class_proportions, args):
        # print(f"Max cost device {max_cost_device.id} exchanged with selected device {candidate_device.id} successfully")
        return True
    else:
        # If the exchange is not successful, restore the devices to the original group
        max_cost_device_edge_server.add_device(max_cost_device, max_cost_device_group_idx)
        candidate_device_edge_server.add_device(candidate_device, candidate_device_group_idx)
        # Delete the devices
        max_cost_device_edge_server.devices.remove(candidate_device)
        max_cost_device_edge_server.group_set[max_cost_device_group_idx].remove(candidate_device)
        candidate_device_edge_server.devices.remove(max_cost_device)
        candidate_device_edge_server.group_set[candidate_device_group_idx].remove(max_cost_device)
        
        return False


def check_data_balance(args, edge_servers: list[EdgeServer]):
    # Check data quantity difference between edge servers is within threshold
    for i in range(len(edge_servers)):
        for j in range(i+1, len(edge_servers)):
            data_diff = edge_servers[i].get_total_data_quantity() - edge_servers[j].get_total_data_quantity()
            if abs(data_diff) > args.data_balance_threshold:
                return False
    return True

def check_data_class_constraint(args, edge_servers: list[EdgeServer], class_proportions: list[float]):
    for edge_server in edge_servers:
        # Check class distribution matches target proportions within threshold
        data_class_list = edge_server.get_data_class_list(args)
        total_data = edge_server.get_total_data_quantity()
        
        if total_data == 0:
            return False
        
        for i in range(len(class_proportions)):
            if abs(data_class_list[i] / total_data - class_proportions[i]) > args.data_class_threshold:
                return False
    return True

def check_data_quantity_constraint(args, edge_servers: list[EdgeServer]):
    # Check all edge servers have minimum required data quantity
    for edge_server in edge_servers:
        if edge_server.get_total_data_quantity() < args.data_quantity_threshold:
            return False
    return True


def check_data_constraint(edge_servers: list[EdgeServer], class_proportions: list[float], args):
    # Check all data constraints are satisfied
    if not (check_data_balance(args, edge_servers) and
            check_data_class_constraint(args, edge_servers, class_proportions) and
            check_data_quantity_constraint(args, edge_servers)):
        return False
    return True


def check_phase_4_feasibility(devices: list[Device], edge_servers: list[EdgeServer], class_proportions: list[float], args):
    # check if all device is properly in the coverage of the connected edge server
    for edge_server in edge_servers:
        for device in edge_server.devices:
            if edge_server.id not in device.connected_edge_server_ids:
                print(f"Device {device.id} is not in the coverage of edge server {edge_server.id}")
    
    # check if the data constraint is satisfied
    if not check_data_constraint(edge_servers, class_proportions, args):
        raise ValueError("Data constraint not satisfied")
    
    
    print("\nFinal Edge Server and Group Results:")
    total_cost = 0
    for edge_server in edge_servers:
        if not check_data_constraint(edge_servers, class_proportions, args):
            raise ValueError("Data constraint not satisfied")
        print(f"\nEdge Server {edge_server.id}:")
        print(f"Total devices: {len(edge_server.devices)}")
        print(f"Total data quantity: {edge_server.get_total_data_quantity()}")
        print(f"Data class distribution: {edge_server.get_data_class_list(args)}")
        
        print("\nGroups:")
        for group_idx, group in enumerate(edge_server.group_set):
            print(f"\tGroup {group_idx}:")
            print(f"\tNumber of devices: {len(group)}")
            print("\tDevices:", [d.id for d in group])

    print(f"\nSystem cost: {cal_system_cost_paper(devices, edge_servers, args)[3]:.2f}")   