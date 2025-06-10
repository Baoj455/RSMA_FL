from utils.device import Device
from torch import nn
import torch
import random
from tqdm import tqdm
from models.Nets import CNNCifar, CNNFmnist, MLP
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import numpy as np

#========================== For Simulation ===================================
def process_device(weight_importance, steps):
    """Process a single device's weight importance to create dropout masks.
    
    Args:
        device_id: ID of the device
        weight_importance: Dictionary mapping layer names to importance tensors
        steps: List of dropout rates to generate masks for
        
    Returns:
        Dictionary containing dropout masks for each rate and layer
    """
    different_drop_rate_masks = {}
    
    for drop_rate in steps:
        different_drop_rate_masks[drop_rate] = {} # {drop_rate: {layer_name: mask_tensor}}
        for layer_name, importance in weight_importance.items():
            # Flatten importance tensor and calculate number of weights to drop
            flat_importance = importance.flatten()
            num_to_drop = int(len(flat_importance) * drop_rate)
            
            # Get indices of least important weights
            sorted_indices = torch.argsort(flat_importance, descending=False)[:num_to_drop]
            
            # Create and apply mask
            mask = torch.ones_like(importance)
            flat_mask = mask.flatten()
            flat_mask[sorted_indices] = 0
            mask = flat_mask.reshape(importance.shape)
            
            different_drop_rate_masks[drop_rate][layer_name] = mask
            
    return different_drop_rate_masks

def create_drop_mask(weight_importance: dict, args):
    """Create dropout masks for all devices using parallel processing."""
    # Calculate dropout rate steps
    step_range = round(args.max_drop_rate * 10)
    steps = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    different_drop_rate_masks = {} # {drop_rate: {layer_name: mask_tensor}}
    
    # Configure number of worker threads
    max_workers = args.num_workers if hasattr(args, 'num_workers') else None
    
    # Process devices in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all device processing tasks
        futures = [
            executor.submit(process_device, weight_importance, steps)
        ]
        
        # Collect results as they complete
        for future in futures:
            different_drop_rate_masks.update(future.result())
    
    return different_drop_rate_masks

def create_random_weight_importance(model: nn.Module, args):
    # If no federated training, construct random importance for each device
    weight_importance = {}
    for name, layer in model.named_parameters():
        if 'fc' in name and 'weight' in name:  # Fully connected layer weights
            weight_importance[name] = torch.rand(layer.shape)
    return weight_importance # {layer_name: importance_tensor}

def create_single_mask_pool(args):
    """Create a single set of masks for all devices."""
    if args.model == 'cnn' and args.dataset == 'cifar':
        model = CNNCifar(model_size1=args.model_size1)
    elif args.model == 'cnn' and args.dataset == 'fmnist':
        model = CNNFmnist(model_size1=args.model_size1, model_size2=args.model_size2)
    elif args.model == 'mlp':
        model = MLP(dim_in=784, dim_out=10)
    else:
        exit('Error: unrecognized model')
    
    weight_importance = create_random_weight_importance(model, args) # {layer_name: importance_tensor}
    different_drop_rate_masks = create_drop_mask(weight_importance, args) # {drop_rate: {layer_name: mask_tensor}}
    # Store the current mask state
    return different_drop_rate_masks

def create_mask_pool(args, mask_pool_size=500):
    """Create a pool of pre-generated dropout masks using multithreading."""
    filepath = f'mask_pool_{args.model}_{args.dataset}_{mask_pool_size}.pt'
    if os.path.exists(filepath):
        mask_pool = torch.load(filepath)
        print(f"Loaded mask pool from {filepath}")
        return mask_pool
    else:
        print(f"No mask pool found at {filepath}, creating new one")

    mask_pool = []
    # Use ThreadPoolExecutor for parallel mask generation
    for _ in tqdm(range(mask_pool_size), desc="Creating mask pool"):
        current_masks = create_single_mask_pool(args)
        mask_pool.append(current_masks)

    torch.save(mask_pool, filepath)
        
    return mask_pool

def apply_mask_from_pool(devices: list[Device], mask_pool: list[dict]):
    """Apply a randomly selected mask from the pool to the devices."""
    selected_mask = random.sample(mask_pool, k=len(devices)) # [drop_rate: {layer_name: mask_tensor}]
    for device, mask in zip(devices, selected_mask):
        device.different_drop_rate_masks = mask.copy() # {drop_rate: {layer_name: mask_tensor}}



#========================== For Algorithm ===================================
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