from utils.device import Device
from utils.edge_server import EdgeServer
from utils.dropout import cal_number_of_weights, update_group_cmn_pvt_part
import torch
from utils.cost import cal_group_cost, device_bw_cost

def Phase_3(edge_servers: list[EdgeServer], devices: list[Device], args):
    # Construct the dropout mask for each device
    for edge_server in edge_servers:
        # Fix: edge_server.groups should be edge_server.group_set
        for group in edge_server.group_set:
            change = True
            # Repeatedly optimize dropout rates
            while change:
                change = False
                # Keep increasing dropout rate of device with highest bandwidth cost
                while True:
                    result, selected_device = stage_1(group=group, args=args)
                    if result:
                        pass
                    else:
                        break
                # Optimize dropout rates of remaining devices
                if selected_device:
                    change = stage_2(selected_device=selected_device, group=group, args=args)

def stage_1(group: list[Device], args):
    old_cost = cal_group_cost(group, args)
    max_bw_cost = float('-inf')
    selected_device = None
    
    # Find device with highest bandwidth cost
    for device in group:
        device_cost = device_bw_cost(device, args)
        if device_cost > max_bw_cost:
            max_bw_cost = device_cost
            selected_device = device

    if not selected_device:
        return False, None

    # Check if increasing dropout rate reduces total cost
    new_drop_rate = round(selected_device.drop_rate + 0.1, 1)  # Round to 1 decimal place
    if new_drop_rate <= args.max_drop_rate:
        selected_device.drop_rate = new_drop_rate
        selected_device.drop_mask = selected_device.different_drop_rate_masks[new_drop_rate]
        update_group_cmn_pvt_part(group, args)
        new_cost = cal_group_cost(group, args)

        if new_cost < old_cost:
            return True, selected_device
        else:
            # Revert changes if cost doesn't decrease
            selected_device.drop_rate = round(selected_device.drop_rate - 0.1, 1)
            selected_device.drop_mask = selected_device.different_drop_rate_masks[selected_device.drop_rate]
            update_group_cmn_pvt_part(group, args)
    
    return False, selected_device

def stage_2(selected_device: Device, group: list[Device], args):
    change = False
    # Sort remaining devices by data quantity in descending order
    remaining_devices = [d for d in group if d != selected_device]
    remaining_devices.sort(key=lambda x: x.data_quantity, reverse=True)
    
    for device in remaining_devices:
        if device.drop_rate >= args.max_drop_rate:
            continue
        # Get list of valid dropout rates to check
        step_range = args.max_drop_rate * 10
        dropout_rates = [round(i * 0.1, 1) for i in range(int(device.drop_rate*10)+1, int(step_range) + 1)]
        
        # Calculate DCMI for each dropout rate
        max_dcmi = float('-inf')
        best_rate = None
        for rate in dropout_rates:
            candidate_mask = device.different_drop_rate_masks[rate]
            dcmi = DCMI(candidate_mask, selected_device.drop_mask, rate)
            if dcmi > max_dcmi:
                max_dcmi = dcmi
                best_rate = rate

        # Try each dropout rate in order of descending DCMI
        old_cost = cal_group_cost(group, args)
        prev_rate = device.drop_rate
        
        # Try new dropout rate
        device.drop_rate = best_rate
        device.drop_mask = device.different_drop_rate_masks[best_rate]
        update_group_cmn_pvt_part(group, args)
        
        new_cost = cal_group_cost(group, args)
            
        if new_cost < old_cost:
            change = True
        else:
            # Revert changes if cost doesn't decrease
            device.drop_rate = prev_rate
            device.drop_mask = device.different_drop_rate_masks[prev_rate]
            update_group_cmn_pvt_part(group, args)
                
    return change

def DCMI(mask_a: dict[str, torch.Tensor], mask_b: dict[str, torch.Tensor], rate: float):
    overlap = {}
    union = {}
    for layer_name, mask in mask_a.items():
        if isinstance(mask, torch.Tensor):
            overlap[layer_name] = mask_a[layer_name] * mask_b[layer_name]
            union[layer_name] = mask_a[layer_name] + mask_b[layer_name]

    overlap_weights = cal_number_of_weights(overlap)
    union_weights = cal_number_of_weights(union)

    return rate * (overlap_weights / union_weights) if union_weights > 0 else 0


def check_phase_3_feasibility(edge_servers: list[EdgeServer], args):
    print("\nPhase 3 Feasibility Check:")
    for i, edge_server in enumerate(edge_servers):
        print(f"\nEdge Server {i}:")
        for group in edge_server.group_set:
            print("\nGroup:")
            for device in group:
                print(f"  Device {device.id}: dropout rate = {device.drop_rate}")

