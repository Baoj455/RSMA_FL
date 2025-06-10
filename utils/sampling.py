#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6


import numpy as np
from torchvision import datasets, transforms
from concurrent.futures import ProcessPoolExecutor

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


def mnist_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    num_shards, num_imgs = num_users * 2, 60000 // num_users // 2
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    # labels = dataset.train_labels.numpy()
    labels = dataset.targets.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate((dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users


def mnist_mix(dataset, num_users, num_cells, edge_server_coverage): # Modified into different data quantity distributions
    """
    Inter-cell IID (pre-split per label), intra-cell non-IID (2 shard per device).
    Data is globally disjoint. Devices only get assigned once even if covered multiple times.
    """
    import numpy as np

    labels = dataset.targets.numpy()
    num_classes = len(np.unique(labels))
    total_data = len(dataset)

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

    # Step 3: Per-cell non-IID device shard assignment
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    assigned_devices = set()

    for cell_id in range(num_cells):
        data_idxs = np.array(cell_class_data[cell_id])
        labels_cell = labels[data_idxs]
        idxs_labels = np.vstack((data_idxs, labels_cell))
        idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
        sorted_idxs = idxs_labels[0, :]

        covered_devices = edge_server_coverage[cell_id]
        unassigned_devices = [d for d in covered_devices if d not in assigned_devices]
        if not unassigned_devices:
            continue

        # Shard-wise split
        device_shard_count = np.random.zipf(a=3, size=len(unassigned_devices))
        # Calculate total number of shards needed based on device_shard_count
        total_shards = sum(device_shard_count)
        base_size = len(sorted_idxs) // total_shards
        remainder = len(sorted_idxs) % total_shards
        
        # Create shards of approximately equal size
        shard_sizes = [base_size + 1 if i < remainder else base_size for i in range(total_shards)]
        
        shards = []
        start = 0
        for size in shard_sizes:
            end = start + size
            shards.append(sorted_idxs[start:end])
            start = end
            
        # Assign shards to devices based on device_shard_count
        shard_pool = list(range(len(shards)))
        for dev_idx, dev in enumerate(unassigned_devices):
            num_shards_for_dev = device_shard_count[dev_idx]
            if len(shard_pool) < num_shards_for_dev:
                break  # Not enough shards left to allocate
                
            selected = np.random.choice(shard_pool, num_shards_for_dev, replace=False)
            shard_pool = list(set(shard_pool) - set(selected))
            dict_users[dev] = np.concatenate([shards[s] for s in selected])
            assigned_devices.add(dev)


    # Check disjoint
    all_data = np.concatenate(list(dict_users.values()))
    assert len(all_data) == len(set(all_data)), "❌ Duplicate sample assigned!"

    return dict_users

# def process_cell(cell_id, class_data, labels, edge_server_coverage, assigned_devices): # For multi-processing
#     data_idxs = np.array(class_data)
#     labels_cell = labels[data_idxs]
#     idxs_labels = np.vstack((data_idxs, labels_cell))
#     idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
#     sorted_idxs = idxs_labels[0, :]

#     covered_devices = edge_server_coverage[cell_id]
#     unassigned_devices = [d for d in covered_devices if d not in assigned_devices]
#     if not unassigned_devices:
#         return {}

#     device_shard_count = np.random.zipf(a=3, size=len(unassigned_devices))
#     total_shards = sum(device_shard_count)
#     base_size = len(sorted_idxs) // total_shards
#     remainder = len(sorted_idxs) % total_shards

#     shard_sizes = [base_size + 1 if i < remainder else base_size for i in range(total_shards)]

#     shards = []
#     start = 0
#     for size in shard_sizes:
#         end = start + size
#         shards.append(sorted_idxs[start:end])
#         start = end

#     shard_pool = list(range(len(shards)))
#     user_dict = {}
#     local_assigned = []

#     for dev_idx, dev in enumerate(unassigned_devices):
#         num_shards_for_dev = device_shard_count[dev_idx]
#         if len(shard_pool) < num_shards_for_dev:
#             break
#         selected = np.random.choice(shard_pool, num_shards_for_dev, replace=False)
#         shard_pool = list(set(shard_pool) - set(selected))
#         user_dict[dev] = np.concatenate([shards[s] for s in selected])
#         local_assigned.append(dev)

#     return user_dict


# def mnist_mix_parallel(dataset, num_users, num_cells, edge_server_coverage): # Multi-processing version
#     labels = dataset.targets.numpy()
#     num_classes = len(np.unique(labels))
#     total_data = len(dataset)

#     # Step 1: Class-wise split
#     class_indices = {i: np.where(labels == i)[0] for i in range(num_classes)}
#     for c in class_indices:
#         np.random.shuffle(class_indices[c])

#     cell_class_data = {i: [] for i in range(num_cells)}
#     for c in range(num_classes):
#         splits = np.array_split(class_indices[c], num_cells)
#         for i in range(num_cells):
#             cell_class_data[i].extend(splits[i].tolist())

#     # Step 2: multiprocessing over cells
#     manager = {}
#     assigned_devices = set()
#     dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}

#     with ProcessPoolExecutor(max_workers = num_cells) as executor:
#         futures = []
#         for cell_id in range(num_cells):
#             futures.append(executor.submit(
#                 process_cell,
#                 cell_id,
#                 cell_class_data[cell_id],
#                 labels,
#                 edge_server_coverage,
#                 assigned_devices.copy(),  # pass snapshot of assigned_devices
#             ))

#         for f in futures:
#             result = f.result()
#             for dev, data in result.items():
#                 dict_users[dev] = data
#                 assigned_devices.add(dev)

#     # Final check
#     all_data = np.concatenate(list(dict_users.values()))
#     assert len(all_data) == len(set(all_data)), "❌ Duplicate sample assigned!"
#     return dict_users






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

'''
def cifar_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from CIFAR dataset
    :param dataset: CIFAR dataset
    :param num_users: Number of users (clients)
    :return: Dictionary with keys as user IDs and values as data indices
    """
    # CIFAR has 10 classes, adjust these numbers as needed
    num_shards, num_imgs_per_shard = 200, 250  # Adjust based on your CIFAR dataset variant and requirement
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(num_shards * num_imgs_per_shard)
    labels = np.array(dataset.targets)  # Assuming dataset.targets exists and is a list of labels

    # Sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # Divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))  # Each user gets 2 shards
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand * num_imgs_per_shard:(rand + 1) * num_imgs_per_shard]), axis=0)

    return dict_users
'''
'''
def cifar_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return:
    """
    # num_shards, num_imgs = 20, 2500
    num_shards, num_imgs = num_users * 2, 50000 // num_users // 2
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    # labels = dataset.train_labels.numpy()
    labels = np.array(dataset.targets)

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, int(num_shards / num_users), replace=False))
        # rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users
'''
def cifar_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from CIFAR dataset
    :param dataset: CIFAR dataset
    :param num_users: Number of users (clients)
    :return: Dictionary with keys as user IDs and values as data indices
    """
    # CIFAR has 10 classes, adjust these numbers as needed
    num_shards, num_imgs_per_shard = num_users * 2, 50000 // num_users // 2  # Adjust based on your CIFAR dataset variant and requirement
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(50000)
    labels = np.array(dataset.targets)  # Assuming dataset.targets exists and is a list of labels

    # Sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # Divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))  # Each user gets 2 shards
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand * num_imgs_per_shard:(rand + 1) * num_imgs_per_shard]), axis=0)

    return dict_users


def cifar_mix(dataset, num_users, num_cells):
    """
    Sample III intra-cell, non-IID inter-cell client data from CIFAR10 dataset
    :param dataset: CIFAR10 dataset
    :param num_users: Total number of users (clients)
    :param num_cells: Number of cells (groups of users)
    :return: Dictionary with keys as user IDs and values as data indices
    """
    num_items = len(dataset.data) // num_cells
    all_idxs = [i for i in range(len(dataset.data))]
    labels = np.array(dataset.targets)
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}

    for i in range(num_cells):
        # Partition 'num_cells' cell datasets
        cell_data_idx = set(np.random.choice(all_idxs, num_items, replace=False))
        # The remaining part is left for other cells
        all_idxs = list(set(all_idxs) - cell_data_idx)
        num_shards, num_imgs = num_users*2 // num_cells, num_items // (num_users*2 // num_cells)
        # Data shards for the current cell
        idx_shard = [k for k in range(num_shards)]
        idxs = list(cell_data_idx)
        labels_cell = labels[idxs]
        print('Cell: {:1d}'.format(i))
        # Sort labels
        idxs_labels = np.vstack((idxs, labels_cell))
        idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
        idxs = idxs_labels[0, :]

        # Divide and assign
        for j in range(num_users // num_cells):
            user_id = i * (num_users // num_cells) + j
            rand_set = set(np.random.choice(idx_shard, 2, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[user_id] = np.concatenate(
                    (dict_users[user_id],
                     idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)

    return dict_users


if __name__ == '__main__':
    dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True)
    num_users, num_cells = 40, 4
    dict_users = cifar_mix(dataset_train, num_users, num_cells)
