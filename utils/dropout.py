from utils.device import Device
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def process_device(device_id, device, weight_importance, steps):
    device.different_drop_rate_masks = {}
    for drop_rate in steps:
        device.different_drop_rate_masks[drop_rate] = {}
        for layer_name, importance in weight_importance.items():
            flat_importance = importance.flatten()
            num_to_drop = int(len(flat_importance) * drop_rate)
            sorted_indices = torch.argsort(flat_importance, descending=False)[:num_to_drop]
            mask = torch.ones_like(importance)
            flat_mask = mask.flatten()
            flat_mask[sorted_indices] = 0
            mask = flat_mask.reshape(importance.shape)
            device.different_drop_rate_masks[drop_rate][layer_name] = mask

def create_drop_mask(devices: list[Device], weight_importance_list: list[dict], args):
    # Calculate range and steps for dropout rates
    step_range = round(args.max_drop_rate * 10)
    steps = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    
    # Set max number of worker threads to use
    max_workers = args.num_workers if hasattr(args, 'num_workers') else None
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for device_id, weight_importance in weight_importance_list.items():
            device = devices[device_id]
            futures.append(executor.submit(process_device, device_id, device, weight_importance, steps))
        for future in futures:
            future.result()  # Wait for all to finish

def create_random_weight_importance(devices: list[Device], args):
    # If no federated training, construct random importance for each device
    weight_importance = {}
    for i in range(len(devices)):
        device_importance = {}
        for name, layer in devices[i].model.named_parameters():
            if 'fc' in name and 'weight' in name:  # Fully connected layer weights
                device_importance[name] = torch.rand(layer.shape)
        weight_importance[devices[i].id] = device_importance
    return weight_importance

def update_group_cmn_pvt_part(group: list[Device]):
    if len(group) == 1:
        group[0].cmn_part = {}
        group[0].pvt_part = group[0].drop_mask
        return

    # Get first device's masks as reference (with copy)
    common_part = {}
    for layer_name, mask in group[0].drop_mask.items():
        common_part[layer_name] = mask.clone()  # Create a copy
    
    # Initialize common part masks with same shape as original masks   
    for device in group[1:]:  # Start from second device
        for layer_name, mask in device.drop_mask.items():
            if isinstance(mask, torch.Tensor):
                common_part[layer_name] = common_part[layer_name] * mask

    # Calculate private part for each device (device mask - common part)
    for device in group:
        device.cmn_part = common_part
        device.pvt_part = {}
        for layer_name in common_part:
            if isinstance(device.drop_mask[layer_name], torch.Tensor):
                device.pvt_part[layer_name] = device.drop_mask[layer_name] - common_part[layer_name]


def cal_number_of_weights(masks: dict[str, torch.Tensor]):
    size = 0
    for mask in masks.values():
        size += mask.sum().item()  # Sum all 1s in the mask
    return size

