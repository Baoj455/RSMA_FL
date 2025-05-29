from utils.device import Device
import torch
import numpy as np

def create_drop_mask(devices: list[Device], weight_importance_list: list[dict], args):
    # Calculate range and steps for dropout rates
    step_range = args.max_drop_rate * 10
    steps = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    
    # Iterate through devices and their weight importance scores
    for device_id, weight_importance in weight_importance_list.items():
        device = devices[device_id]
        device.different_drop_rate_masks = {}
        
        # For each dropout rate
        for drop_rate in steps:
            device.different_drop_rate_masks[drop_rate] = {}
            
            # For each layer in the model
            for layer_name, importance in weight_importance.items():
                # Flatten importance tensor and get sorted indices
                flat_importance = importance.flatten()
                sorted_indices = torch.argsort(flat_importance)
                
                # Calculate number of weights to drop
                num_weights = len(flat_importance)
                num_to_drop = int(num_weights * drop_rate)
                
                # Create binary mask - 1 for kept weights, 0 for dropped
                mask = torch.ones_like(importance)
                flat_mask = mask.flatten()
                flat_mask[sorted_indices[:num_to_drop]] = 0
                mask = flat_mask.reshape(importance.shape)
                
                # Store the mask
                device.different_drop_rate_masks[drop_rate][layer_name] = mask
            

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

def update_group_cmn_pvt_part(group: list[Device], args):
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
                common_part[layer_name] = torch.logical_and(common_part[layer_name], mask)
            else:
                common_part[layer_name] &= mask

    # Calculate private part for each device (device mask - common part)
    for device in group:
        device.cmn_part = common_part
        device.pvt_part = {}
        for layer_name in common_part:
            if isinstance(device.drop_mask[layer_name], torch.Tensor):
                device.pvt_part[layer_name] = torch.logical_and(device.drop_mask[layer_name], torch.logical_not(common_part[layer_name]))
            else:
                device.pvt_part[layer_name] = device.drop_mask[layer_name] - common_part[layer_name]


def cal_number_of_weights(masks: list[torch.Tensor]):
    size = 0
    for mask in masks:
        size += mask.sum().item()  # Sum all 1s in the mask
    return size

