#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6


import numpy as np
from torchvision import datasets, transforms
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

def mnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def mnist_mix(dataset, num_users, num_cells, edge_server_coverage): # Modified into different data quantity distributions
    """
    Inter-cell IID (pre-split per label), intra-cell non-IID (2 shard per device).
    Data is globally disjoint. Devices only get assigned once even if covered multiple times.
    """
    import numpy as np

    labels = dataset.targets.numpy()
    num_classes = len(np.unique(labels))

    # Step 1: Class-wise index map, shuffle & split to each cell
    class_indices = {i: np.where(labels == i)[0] for i in range(num_classes)}
    for c in class_indices:
        np.random.shuffle(class_indices[c])

    # Step 2: Split each class into num_cells approximately equal parts
    cell_class_data = {i: [] for i in range(num_cells)}
    for c in range(num_classes):
        splits = np.array_split(class_indices[c], num_cells)
        for i in range(num_cells):
            cell_class_data[i].extend(splits[i].tolist())

    # Step 3: Per-cell Dirichlet device-class assignment
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    assigned_devices = set()
    
    for cell_id in range(num_cells):
        covered_devices = edge_server_coverage[cell_id]
        unassigned_devices = [d for d in covered_devices if d not in assigned_devices]
        if not unassigned_devices:
            continue

        num_dev = len(unassigned_devices)
        dev_data = {d: [] for d in unassigned_devices}

        # assign Dirichlet proportion to each class
        for cls in range(num_classes):
            cls_indices = [i for i in cell_class_data[cell_id] if labels[i] == cls]
            if not cls_indices:
                continue
            cls_indices = np.array(cls_indices)
            np.random.shuffle(cls_indices)


            alpha = 0.3
            proportions = np.random.dirichlet([alpha] * num_dev)
            sample_counts = (proportions * len(cls_indices)).astype(int)

            # correct the total number of samples
            while sample_counts.sum() < len(cls_indices):
                sample_counts[np.argmin(sample_counts)] += 1
            while sample_counts.sum() > len(cls_indices):
                sample_counts[np.argmax(sample_counts)] -= 1

            # split data and assign
            start = 0
            for i, d in enumerate(unassigned_devices):
                count = sample_counts[i]
                dev_data[d].extend(cls_indices[start:start + count])
                start += count

        # finally, assign the remaining data to each device
        for d in unassigned_devices:
            dict_users[d] = np.array(dev_data[d])
            assigned_devices.add(d)


    # Check disjoint
    all_data = np.concatenate(list(dict_users.values()))
    assert len(all_data) == len(set(all_data)), "❌ Duplicate sample assigned!"

    return dict_users

def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def cifar_mix(dataset, num_users, num_cells, edge_server_coverage):
    """
    Inter-cell IID (per-class balanced), intra-cell non-IID (Dirichlet 0.3 per class).
    Data is globally disjoint. Each device is only assigned once even if covered by multiple edge servers.
    
    Parameters:
        dataset: torchvision.datasets.CIFAR10 (with dataset.targets)
        num_users: total number of devices
        num_cells: total number of edge servers (cells)
        edge_server_coverage: list of list, edge_server_coverage[i] = list of device IDs covered by cell i

    Returns:
        dict_users: dict, key=device_id, value=list of sample indices
    """

    labels = np.array(dataset.targets)
    num_classes = len(np.unique(labels))

    # Step 1: Class-wise index map, shuffle & split into cells
    class_indices = {i: np.where(labels == i)[0] for i in range(num_classes)}
    for c in class_indices:
        np.random.shuffle(class_indices[c])

    # Step 2: Split each class into num_cells chunks (to simulate inter-cell IID)
    cell_class_data = {i: [] for i in range(num_cells)}
    for c in range(num_classes):
        splits = np.array_split(class_indices[c], num_cells)
        for i in range(num_cells):
            cell_class_data[i].extend(splits[i].tolist())

    # Step 3: Assign cell's data to its covered devices using Dirichlet distribution (intra-cell non-IID)
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    assigned_devices = set()

    for cell_id in range(num_cells):
        covered_devices = edge_server_coverage[cell_id]
        unassigned_devices = [d for d in covered_devices if d not in assigned_devices]
        if not unassigned_devices:
            continue

        num_dev = len(unassigned_devices)
        dev_data = {d: [] for d in unassigned_devices}

        # Assign class samples to devices using Dirichlet distribution
        for cls in range(num_classes):
            cls_indices = [i for i in cell_class_data[cell_id] if labels[i] == cls]
            if not cls_indices:
                continue
            cls_indices = np.array(cls_indices)
            np.random.shuffle(cls_indices)

            alpha = 0.3  # non-IID level
            proportions = np.random.dirichlet([alpha] * num_dev)
            sample_counts = (proportions * len(cls_indices)).astype(int)

            # Fix rounding error
            while sample_counts.sum() < len(cls_indices):
                sample_counts[np.argmin(sample_counts)] += 1
            while sample_counts.sum() > len(cls_indices):
                sample_counts[np.argmax(sample_counts)] -= 1

            start = 0
            for i, d in enumerate(unassigned_devices):
                count = sample_counts[i]
                dev_data[d].extend(cls_indices[start:start + count])
                start += count

        for d in unassigned_devices:
            dict_users[d] = np.array(dev_data[d])
            assigned_devices.add(d)

    # Check disjoint
    all_data = np.concatenate(list(dict_users.values()))
    assert len(all_data) == len(set(all_data)), "❌ Duplicate sample assigned!"

    return dict_users



if __name__ == '__main__':
    dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True)
    num_users, num_cells = 100, 10
    edge_server_coverage = [list(range(i * 10, (i + 1) * 10)) for i in range(num_cells)]
    dict_users = cifar_mix(dataset_train, num_users, num_cells, edge_server_coverage)

    labels = np.array(dataset_train.targets)

    for user_id, indices in dict_users.items():
        user_labels = labels[indices]
        class_count = Counter(user_labels)
        print(f"User {user_id} class counts: {class_count}")

