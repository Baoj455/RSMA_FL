#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import copy
import torch
import matplotlib
matplotlib.use('Agg')
import pandas as pd
from utils.options import args_parser
from models.Update import Client
from models.Fed import FedAvg
from models.test import test_img
from models.model_dataset_selection import Model_Dataset
from utils.initialize import initialize_edge_servers, initialize_system, initialize_global_class_proportions, initialize_devices
from utils.dropout import create_drop_mask, apply_dropout_mask, compute_dropout_correlation_table
from Baseline.baseline_algo import baseline1, baseline2, baseline3, baseline4
from Algorithm.MDSGD import MDSGD
import os
def restore_original_structure(original_model, trained_weights, device_mask):
    restored_weights = {}
    
    for name, original_param in original_model.named_parameters():
        if name in device_mask:
            mask = device_mask[name]
            original_weight = original_param.data.clone()
            trained_weight = trained_weights[name]
            
            restored_weight = original_weight.clone()
            restored_weight[mask == 1] = trained_weight[mask == 1]
            restored_weights[name] = restored_weight
        else:
            restored_weights[name] = trained_weights[name]
    
    return restored_weights

def update_different_drop_rate_masks(args, devices, w_importance_table):
    for device in devices:
        device.different_drop_rate_masks = create_drop_mask(args, w_importance_table[device.id])

def init_edge_device_training(args, net_glob_fed, dict_users, dataset_train, w_importance_table):
    idxs_cells = [i for i in range(args.num_cells)]
    w_edges_fed = []
    for idx_c in idxs_cells:
        net_edge_fed = copy.deepcopy(net_glob_fed)
        for edge_iter in range(args.num_edge_steps):
            w_locals_fed = []
            idxs_users = [i for i in range(args.num_users//args.num_cells)]
            for idx in idxs_users:
                local = Client(args=args, dataset=dataset_train, idxs=dict_users[idx_c*(args.num_users//args.num_cells)+idx])
                w_fed, _ = local.train(net=copy.deepcopy(net_edge_fed).to(args.device))
                # edge server need to collect models of clients
                w_locals_fed.append(copy.deepcopy(w_fed))
                # Initialize the weight importance table for each device by the first iteration
                for key in w_fed.keys():
                    if 'fc' in key and 'weight' in key:
                        w_importance_table[idx_c*(args.num_users//args.num_cells)+idx][key] = torch.abs(w_fed[key] - net_edge_fed.state_dict()[key])
            # update edge server's model weights
            w_edge_fed = FedAvg(w_locals_fed)
            # edge server update edge model
            net_edge_fed.load_state_dict(w_edge_fed)
        w_edges_fed.append(w_edge_fed) # HFL
    # global server update the global model
    net_glob_fed.load_state_dict(FedAvg(w_edges_fed)) # HFL, global federated averaging

def edge_device_training(args, edge_servers, net_glob_fed, dict_users, dataset_train, w_importance_table):
    w_edges_fed = []
    for edge_server in edge_servers:
        net_edge_fed = copy.deepcopy(net_glob_fed)
        for edge_iter in range(args.num_edge_steps):
            w_locals_fed = []
            for device in edge_server.devices:
                local = Client(args=args, dataset=dataset_train, idxs=dict_users[device.id])
                # Apply the dropout mask to the model
                sub_model = apply_dropout_mask(copy.deepcopy(net_edge_fed), device.drop_mask)
                w_fed, _ = local.train(net=sub_model.to(args.device))
                # Restore the original structure of the model
                w_fed = restore_original_structure(net_edge_fed, w_fed, device.drop_mask)
                # edge server need to collect models of clients
                w_locals_fed.append(copy.deepcopy(w_fed))
                # update the weight importance table for each device
                for key in w_fed.keys():
                    if 'fc' in key and 'weight' in key:
                        w_importance_table[device.id][key] = torch.abs(w_fed[key] - net_edge_fed.state_dict()[key])
            # update edge server's model weights
            w_edge_fed = FedAvg(w_locals_fed)
            # edge server update edge model
            net_edge_fed.load_state_dict(w_edge_fed)
        w_edges_fed.append(w_edge_fed) # HFL
    # global server update the global model
    net_glob_fed.load_state_dict(FedAvg(w_edges_fed)) # HFL, global federated averaging
    
if __name__ == '__main__':
    args = args_parser()
    '''
    args.num_users = 90
    args.model = 'mlp'
    args.dataset = 'mnist'
    args.epochs = 50
    args.local_ep = 1
    args.num_cells = 3
    args.num_edge_steps = 5
    args.local_bs = 64
    '''
    algo_list = [
        ('MDSGD', MDSGD),
        ('SGC+CADD', baseline1),
        ('CDC+CADD', baseline2),
        ('SGC+WRDD', baseline3),
        ('CDC+WRDD', baseline4),
    ]

    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    print(args.device)
    
    # Initialize system and edge servers
    association_map, correlation_tables = initialize_system(
        args.num_users, args.num_cells, args.cell_radius, args.num_antennas
    )
    edge_servers, edge_server_coverage = initialize_edge_servers(
        args.num_cells, args, association_map
    )
    
    net_glob_fed, dict_users, dataset_train, dataset_test = Model_Dataset(args, edge_server_coverage)
    class_proportions = initialize_global_class_proportions(dataset_train)

    devices = initialize_devices(
        args.num_users, dict_users, dataset_train, association_map, net_glob_fed, args
    )

    devices_backup = copy.deepcopy(devices)
    edge_servers_backup = copy.deepcopy(edge_servers)
    net_glob_fed_backup = copy.deepcopy(net_glob_fed)

    accuracy_data = []

    dropout_penalty_list = [20, 40, 60, 80, 100]
    dropout_penalty_data = []

for dropout_penalty in dropout_penalty_list:
    args.dropout_penalty = dropout_penalty
    print(f"Running {args.dropout_penalty}...")
    for algo_name, algo_func in algo_list:
        print(f"Running {algo_name}...")
        devices = copy.deepcopy(devices_backup)
        edge_servers = copy.deepcopy(edge_servers_backup)
        net_glob_fed = copy.deepcopy(net_glob_fed_backup)

        # Calculate the dropout correlation table and device.different_drop_rate_masks
        print(net_glob_fed)
        global_acc_train_list_fed = []
        global_acc_test_list_fed = []
        
        # initial status training acc
        global_acc_train_fed, _ = test_img(net_glob_fed, dataset_train, args)
        global_acc_train_list_fed.append(global_acc_train_fed)
        # initial status testing acc
        global_acc_test_fed, _ = test_img(net_glob_fed, dataset_test, args)
        global_acc_test_list_fed.append(global_acc_test_fed)
        print('Initial Global training accuracy {:.3f}'.format(global_acc_train_fed))
        print('Initial Global test accuracy {:.3f}'.format(global_acc_test_fed))
        # Record initial accuracy
        accuracy_data.append({
            'algo': algo_name,
            'Epoch': -1,
            'Training_Accuracy': global_acc_train_fed.item(),
            'Testing_Accuracy': global_acc_test_fed.item()
        })
        w_importance_table = [{} for _ in range(args.num_users)]
        ##################################################### Training #########################################################
        for iter in range(args.epochs):
            if iter == 0: # initial training to get the weight importance
                init_edge_device_training(args, net_glob_fed, dict_users, dataset_train, w_importance_table)

                # Calculate the dropout correlation table and update the different_drop_rate_masks
                dropout_correlation_table = compute_dropout_correlation_table(args, w_importance_table)
                update_different_drop_rate_masks(args, devices, w_importance_table)
                # Run algorithm
                algo_func(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table)


            elif iter % 5 == 4: # every 5 epochs, we need to update the weight importance and run for the algorithm
                # HFL, global federated averaging
                edge_device_training(args, edge_servers, net_glob_fed, dict_users, dataset_train, w_importance_table)
                # Update the weight importance and dropout mask for each device
                update_different_drop_rate_masks(args, devices, w_importance_table)
                # Update the dropout mask for each device
                for device in devices:
                    device.drop_mask = device.different_drop_rate_masks[device.drop_rate]

            else: # Continue training
                # HFL, global federated averaging
                edge_device_training(args, edge_servers, net_glob_fed, dict_users, dataset_train, w_importance_table)
    ##################################################### Training #########################################################
            global_acc_train_fed, _ = test_img(net_glob_fed, dataset_train, args)
            global_acc_train_list_fed.append(global_acc_train_fed)
            print('Round {:3d}, Global training accuracy of HFL {:.3f}'.format(iter, global_acc_train_fed))
            global_acc_test_fed, _ = test_img(net_glob_fed, dataset_test, args)
            global_acc_test_list_fed.append(global_acc_test_fed)
            print('Round {:3d}, Global test accuracy of HFL {:.3f}'.format(iter, global_acc_test_fed))
            accuracy_data.append({
                'algo': algo_name,
                'Epoch': iter,
                'Training_Accuracy': global_acc_train_fed.item(),
                'Testing_Accuracy': global_acc_test_fed.item()
            })
        # Record the accuracy data for each dropout penalty
        dropout_penalty_data.append({
            'algo': algo_name,
            'dropout_penalty': dropout_penalty,
            'Training_Accuracy': global_acc_train_fed.item(),
            'Testing_Accuracy': global_acc_test_fed.item()
        })

    # Create DataFrame and save to xlsx
    df_accuracy = pd.DataFrame(accuracy_data)
    # Sort the results by algorithm
    algo_order = ['MDSGD', 'SGC+CADD', 'CDC+CADD', 'SGC+WRDD', 'CDC+WRDD']
    df_accuracy['algo'] = pd.Categorical(df_accuracy['algo'], categories=algo_order, ordered=True)
    df_accuracy = df_accuracy.sort_values(by=['algo', 'Epoch'])
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    xlsx_filename = f'accuracy_results_{args.dataset}.xlsx'
    df_accuracy.to_excel(os.path.join(output_dir, xlsx_filename), index=False)
    print(f'\nAccuracy results saved to: {xlsx_filename}')

    df_dropout_penalty = pd.DataFrame(dropout_penalty_data)
    # Sort the results by algorithm
    algo_order = ['MDSGD', 'SGC+CADD', 'CDC+CADD', 'SGC+WRDD', 'CDC+WRDD']
    df_dropout_penalty['algo'] = pd.Categorical(df_dropout_penalty['algo'], categories=algo_order, ordered=True)
    df_dropout_penalty = df_dropout_penalty.sort_values(by=['algo', 'dropout_penalty'])
    output_dir = 'results'
    xlsx_filename = f'dropout_penalty_accuracy_results_{args.dataset}.xlsx'
    df_dropout_penalty.to_excel(os.path.join(output_dir, xlsx_filename), index=False)
    print(f'\nDropout penalty results saved to: {xlsx_filename}')