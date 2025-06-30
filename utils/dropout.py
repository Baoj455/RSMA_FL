from utils.device import Device
from torch import nn
import torch
import random
from tqdm import tqdm
from models.Nets import CNNCifar, CNNFmnist, MLP
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import numpy as np
import scipy.stats

#========================== For Simulation ===================================
def create_drop_mask(args, weight_importance: dict):
    """Create dropout masks for all devices using parallel processing."""
    # Calculate dropout rate steps
    step_range = round(args.max_drop_rate * 10)
    steps = [round(i * 0.1, 1) for i in range(int(step_range) + 1)]
    different_drop_rate_masks = {} # {drop_rate: {layer_name: mask_tensor}}
    
    # Configure number of worker threads
    max_workers = args.num_workers if hasattr(args, 'num_workers') else None
    
    def process_device(weight_importance, steps): # Create dropout masks for a single device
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

def create_single_mask_pool(args, weight_importance_table):
    """Create a single set of masks for all devices."""
    if args.model == 'mlp' and args.dataset == 'mnist':
        model = MLP(dim_in=784, dim_out=10)
    elif args.model == 'mlp' and args.dataset == 'cifar':
        model = MLP(dim_in=3072, dim_out=10)
    else:
        exit('Error: unrecognized model')
    
    weight_importance = create_random_weight_importance(model, args) # {layer_name: importance_tensor}
    weight_importance_table.append(weight_importance)
    different_drop_rate_masks = create_drop_mask(args, weight_importance) # {drop_rate: {layer_name: mask_tensor}}
    # Store the current mask state
    return different_drop_rate_masks

def compute_dropout_correlation_table(args, weight_importance_table: list[dict]): #{layer_name: importance_tensor}
    dropout_correlation_table = np.zeros((len(weight_importance_table), len(weight_importance_table)))
    max_workers = args.num_workers if hasattr(args, 'num_workers') else None
    def compute_correlation(i, j):
        correlation = 0
        for layer_name, importance in weight_importance_table[i].items():
            importance_i = importance.flatten().cpu().numpy()
            importance_j = weight_importance_table[j][layer_name].flatten().cpu().numpy()
            correlation += (1 + scipy.stats.spearmanr(importance_i, importance_j)[0]) / 2
        return correlation / len(weight_importance_table[i])

    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for i in tqdm(range(len(weight_importance_table)), desc="Creating dropout correlation table"):
            for j in range(i+1, len(weight_importance_table)):
                futures.append((i, j, executor.submit(compute_correlation, i, j)))
        
        # Collect results and update correlation table
        for i, j, future in futures:
            correlation = future.result()
            dropout_correlation_table[i, j] = correlation
            dropout_correlation_table[j, i] = correlation
    
    print(f"Dropout correlation table created successfully with shape {dropout_correlation_table.shape}")
        
    return dropout_correlation_table


    

def create_mask_pool(args, mask_pool_size=10):
    """Create a pool of pre-generated dropout masks using multithreading."""
    filepath_mask_pool = f'mask_pool_{args.model}_{args.dataset}_{mask_pool_size}.pt'
    filepath_dropout_correlation_table = f'dropout_correlation_table_{args.model}_{args.dataset}_{mask_pool_size}.pt'

    if os.path.exists(filepath_mask_pool) and os.path.exists(filepath_dropout_correlation_table):
        mask_pool = torch.load(filepath_mask_pool, weights_only=False)
        dropout_correlation_table = torch.load(filepath_dropout_correlation_table, weights_only=False)
        print(f"Loaded mask pool from {filepath_mask_pool}")
        print(f"Loaded dropout correlation table from {filepath_dropout_correlation_table}")
        return mask_pool, dropout_correlation_table
    else:
        print(f"No mask pool found at {filepath_mask_pool}, creating new one")
        print(f"No dropout correlation table found at {filepath_dropout_correlation_table}, creating new one")

    mask_pool = []
    weight_importance_table = []
    # Use ThreadPoolExecutor for parallel mask generation
    for _ in tqdm(range(mask_pool_size), desc="Creating mask pool"):
        current_masks = create_single_mask_pool(args, weight_importance_table)
        mask_pool.append(current_masks)

    dropout_correlation_table = compute_dropout_correlation_table(args, weight_importance_table)
    torch.save(dropout_correlation_table, filepath_dropout_correlation_table)
    torch.save(mask_pool, filepath_mask_pool)
        
    return mask_pool, dropout_correlation_table

def apply_mask_from_pool(devices: list[Device], mask_pool: list[dict], dropout_correlation_table: np.ndarray):
    """Apply a randomly selected mask from the pool to the devices and construct correlation matrix."""
    selected_indices = random.sample(range(len(mask_pool)), k=len(devices))
    selected_mask = [mask_pool[i] for i in selected_indices]

    for device, mask in zip(devices, selected_mask):
        device.different_drop_rate_masks = mask.copy()

    # Construct a new dropout correlation table
    new_dropout_correlation_table = np.zeros((len(devices), len(devices)))
    for i in range(len(devices)):
        for j in range(i + 1, len(devices)):
            corr = dropout_correlation_table[selected_indices[i], selected_indices[j]]
            new_dropout_correlation_table[i, j] = corr
            new_dropout_correlation_table[j, i] = corr

    return new_dropout_correlation_table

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

#========================== For HFL Implementation ===================================
def apply_dropout_mask(model: nn.Module, drop_mask: dict[str, torch.Tensor]):
    for name, layer in model.named_parameters():
        if name in drop_mask:
            layer.data = layer.data * drop_mask[name]
    return model
