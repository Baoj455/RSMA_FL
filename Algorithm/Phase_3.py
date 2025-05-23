from utils.device import Device
from utils.edge_server import Edge_Server
from utils.dropout import cal_number_of_weights
import torch


def Phase_3(edge_servers: list[Edge_Server], devices: list[Device], args):
    # Construct the dropout mask for each device
    for edge_server in edge_servers:
        for group in edge_server.groups:
            # step 2: select the device with the highest bw_cost
            max_bw_cost = float('-inf')
            for device in group:
                if device.bw_cost > max_bw_cost:
                    max_bw_cost = device.bw_cost
                    selected_device = device
            # step 3: let the dropout rate of the selected device + 0.1, calculate the total cost
            selected_device.drop_rate += 0.1


def DCMI(mask_a : list[torch.Tensor], mask_b : list[torch.Tensor]):
    overlap = {}
    for layer_name, mask in mask_a.items():
        if isinstance(mask, torch.Tensor):
            overlap[layer_name] = mask_a[layer_name] & mask_b[layer_name]

    DCMI = cal_number_of_weights(overlap) / cal_number_of_weights(mask_b)
    return DCMI

