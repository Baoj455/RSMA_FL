"""Utility helpers for building a lightweight network environment without RSMA specifics.

The helper functions in this module focus on the five knobs mentioned by the user:
1. Number of MEC servers.
2. Number of clients.
3. Channel gains and achievable data rates between clients and MECs.
4. Mapping client computation capability to a KAN grid size.
5. Creating and assigning a random data-distribution table per client.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from utils.device import Device
from utils.edge_server import EdgeServer
from utils.initialize import (
    initialize_devices,
    initialize_edge_servers,
    initialize_system,
)
from utils.RSMA import cal_pvt_rate

ArrayLike = np.ndarray


def _get_default(value, fallback):
    return value if value is not None else fallback


def generate_data_distribution_table(
    num_clients: int,
    num_classes: int,
    total_samples: int,
    min_per_client: int = 10,
    dirichlet_alpha: float = 0.6,
    rng: Optional[np.random.Generator] = None,
) -> ArrayLike:
    """Create a random (#clients x #classes) table of integer sample counts."""
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if total_samples < num_clients * min_per_client:
        raise ValueError("total_samples is too small for the requested minimum per client")

    rng = rng or np.random.default_rng()

    # Guarantee a floor per client, then distribute the remainder.
    table = np.zeros((num_clients, num_classes), dtype=int)
    base_allocation = np.full(num_clients, min_per_client, dtype=int)
    remaining = total_samples - base_allocation.sum()
    if remaining > 0:
        extra = rng.multinomial(remaining, np.ones(num_clients) / num_clients)
    else:
        extra = np.zeros(num_clients, dtype=int)
    client_totals = base_allocation + extra

    # Dirichlet draw controls within-client class balance.
    alpha_vec = np.full(num_classes, dirichlet_alpha)
    for client_idx, total in enumerate(client_totals):
        if total == 0:
            continue
        class_mix = rng.dirichlet(alpha_vec)
        class_counts = rng.multinomial(total, class_mix)
        table[client_idx] = class_counts

    return table


def instantiate_devices_from_distribution(
    association_map: List[Dict],
    args,
    data_distribution_table: Optional[ArrayLike] = None,
    model=None,
) -> List[Device]:
    """Create Device objects driven purely by synthetic data statistics."""
    num_devices = len(association_map)
    if data_distribution_table is not None and len(data_distribution_table) != num_devices:
        raise ValueError("Data distribution table length must match number of devices")

    devices: List[Device] = []
    cursor = 0
    for device_id, info in enumerate(association_map):
        class_list = (
            data_distribution_table[device_id].tolist()
            if data_distribution_table is not None
            else None
        )
        total_samples = int(sum(class_list)) if class_list is not None else 0
        data_indices = list(range(cursor, cursor + total_samples))
        cursor += total_samples

        device = Device(
            device_id=device_id,
            association_map=info,
            data_idxs=data_indices,
            dataset=None,
            drop_mask={},
            model=model,
            args=args,
            data_class_list=class_list,
        )
        if class_list is not None:
            device.update_data_profile(class_list)
        devices.append(device)
    return devices


def assign_devices_to_edge_servers(
    edge_servers: List[EdgeServer],
    devices: List[Device],
    strategy: str = "strongest",
) -> None:
    """Attach each device to an edge server. Default strategy selects the strongest channel."""
    for server in edge_servers:
        server.devices.clear()
        server.group_set.clear()

    for device in devices:
        if not device.connected_edge_server_ids:
            continue
        if strategy == "round_robin":
            target = device.connected_edge_server_ids[0]
        else:  # strongest channel gain by magnitude
            target = max(
                device.connected_edge_server_ids,
                key=lambda edge_id: np.linalg.norm(device.channel_gain[edge_id]),
            )
        edge_servers[target].add_device(device)


def assign_single_user_precoders(
    edge_servers: List[EdgeServer],
    tx_power_per_device: float,
) -> None:
    """Set a simple MRT precoder per device so cal_pvt_rate can be reused."""
    if tx_power_per_device <= 0:
        raise ValueError("tx_power_per_device must be positive")

    for edge_server in edge_servers:
        for device in edge_server.devices:
            channel = device.channel_gain.get(edge_server.id)
            if channel is None or np.linalg.norm(channel) == 0:
                device.pvt_precoder = None
                device.pvt_pow = 0
                continue
            normalized = np.conjugate(channel) / np.linalg.norm(channel)
            device.pvt_precoder = np.sqrt(tx_power_per_device) * normalized
            device.pvt_pow = tx_power_per_device


def compute_data_rates(edge_servers: List[EdgeServer], args) -> Dict[Tuple[int, int], float]:
    """Return the private-link rate for each (device, edge_server) pair actually served."""
    rates: Dict[Tuple[int, int], float] = {}
    for edge_server in edge_servers:
        for device in edge_server.devices:
            rate = cal_pvt_rate(device, edge_server, edge_servers, args)
            rates[(device.id, edge_server.id)] = rate
            device.pvt_rate = rate
    return rates


def map_capability_to_kan_grid(
    devices: Iterable[Device],
    min_grid: int = 4,
    max_grid: int = 32,
) -> Dict[int, int]:
    """Map computation capability to an integer KAN grid size."""
    if min_grid <= 0 or max_grid < min_grid:
        raise ValueError("Invalid KAN grid range")

    devices = list(devices)
    if not devices:
        return {}

    comp_values = np.array([device.comp_capability for device in devices], dtype=float)
    low = comp_values.min()
    high = comp_values.max()
    grid_map: Dict[int, int] = {}

    for device, cap in zip(devices, comp_values):
        if high == low:
            normalized = 0.0
        else:
            normalized = (cap - low) / (high - low)
        grid = int(round(min_grid + normalized * (max_grid - min_grid)))
        grid = max(min_grid, min(max_grid, grid))
        device.kan_grid_size = grid
        grid_map[device.id] = grid
    return grid_map


def build_network_environment(
    args,
    num_clients: int,
    num_mecs: int,
    *,
    total_samples: int,
    dataset_train=None,
    dict_users: Optional[Dict[int, List[int]]] = None,
    model=None,
    cell_radius: Optional[int] = None,
    num_antennas: Optional[int] = None,
    tx_power_per_device: Optional[float] = None,
    dirichlet_alpha: float = 0.6,
    min_per_client: int = 10,
    kan_grid_range: Tuple[int, int] = (4, 32),
) -> SimpleNamespace:
    """High-level helper assembling everything needed for the simplified setting."""
    cell_radius = _get_default(cell_radius, getattr(args, 'cell_radius', 300))
    num_antennas = _get_default(num_antennas, getattr(args, 'num_antennas', 1))

    association_map = initialize_system(
        num_devices=num_clients,
        num_edge_servers=num_mecs,
        cell_radius=cell_radius,
        num_antennas=num_antennas,
    )

    edge_servers, edge_coverage = initialize_edge_servers(
        num_edge_servers,
        args,
        association_map,
    )

    if dataset_train is not None and dict_users is not None and model is not None:
        devices = initialize_devices(
            num_clients,
            dict_users,
            dataset_train,
            association_map,
            model,
            args,
        )
        data_distribution = np.array([device.data_class_list for device in devices])
    else:
        data_distribution = generate_data_distribution_table(
            num_clients,
            getattr(args, 'num_classes', 10),
            total_samples,
            min_per_client=min_per_client,
            dirichlet_alpha=dirichlet_alpha,
        )
        devices = instantiate_devices_from_distribution(
            association_map,
            args,
            data_distribution_table=data_distribution,
            model=model,
        )

    assign_devices_to_edge_servers(edge_servers, devices)

    if tx_power_per_device is None:
        total_power = getattr(args, 'total_power_budget', 1.0)
        tx_power_per_device = total_power / max(1, num_clients)
    assign_single_user_precoders(edge_servers, tx_power_per_device)

    rates = compute_data_rates(edge_servers, args)
    kan_grid_map = map_capability_to_kan_grid(devices, *kan_grid_range)

    summary = SimpleNamespace(
        devices=devices,
        edge_servers=edge_servers,
        association_map=association_map,
        edge_server_coverage=edge_coverage,
        data_distribution=data_distribution,
        data_rates=rates,
        kan_grid_map=kan_grid_map,
        tx_power_per_device=tx_power_per_device,
    )
    return summary


def summarize_channel_gains(devices: Iterable[Device]) -> Dict[int, Dict[int, float]]:
    """Return |h| values for every (device, connected_edge) pair for easy inspection."""
    summary: Dict[int, Dict[int, float]] = defaultdict(dict)
    for device in devices:
        for edge_id, gain in device.channel_gain.items():
            summary[device.id][edge_id] = float(np.linalg.norm(gain))
    return summary

