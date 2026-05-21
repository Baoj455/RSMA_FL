import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
import sys
import numpy as np

# Configuration Dictionary
PLOT_CONFIGS = {
    'time_threshold': {
        'file_path': 'results/system_costs_time_threshold.xlsx',
        'x_column': 'time_threshold',
        'x_label': 'Time Threshold',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'time_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'time_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'time_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'time_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'time_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'time_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'time_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'time_CR_mismatch.png'},
        ]
    },
    'noise_power': {
        'file_path': 'results/system_costs_noise_power.xlsx',
        'x_column': 'noise_dbm_per_hz',
        'x_label': 'Noise Power (dBm/Hz)',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'noise_power_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'noise_power_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'noise_power_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'noise_power_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'noise_power_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'noise_power_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'noise_power_sum_rate.png'},
            {'y_column': 'avg_common_rate', 'y_label': 'Common Rate', 'output_filename': 'noise_power_common_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'noise_power_CR_mismatch.png'},
        ]
    },
    'cell_radius': {
        'file_path': 'results/system_costs_cell_radius.xlsx',
        'x_column': 'cell_radius',
        'x_label': 'Cell Radius (m)',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'cell_radius_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'cell_radius_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'cell_radius_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'cell_radius_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'cell_radius_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'cell_radius_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'cell_radius_sum_rate.png'},
            {'y_column': 'avg_common_rate', 'y_label': 'Common Rate', 'output_filename': 'cell_radius_common_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'cell_radius_CR_mismatch.png'},
        ]
    },
    'social_density': {
        'file_path': 'results/system_costs_social_density.xlsx',
        'x_column': 'social_p',
        'x_label': 'Social Connection Probability',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'social_density_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'social_density_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'social_density_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'social_density_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'social_density_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'social_density_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'social_density_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'social_density_CR_mismatch.png'},
        ]
    },
    'social_rate_bw': {
        'file_path': 'results/system_costs_social_rate_bw.xlsx',
        'x_column': 'social_p',
        'x_label': 'Social Connection Probability',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'social_density_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'social_density_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'social_density_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'social_density_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'social_density_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'social_density_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'social_density_sum_rate.png'},
            {'y_column': 'avg_common_rate', 'y_label': 'Common Rate', 'output_filename': 'social_density_common_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'social_density_CR_mismatch.png'},
        ]
    },
    'noise_rate_bw': {
        'file_path': 'results/system_costs_noise_rate_bw.xlsx',
        'x_column': 'noise_dbm_per_hz',
        'x_label': 'Noise Power (dBm/Hz)',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'noise_power_bandwidth_cost.png'},
            {'y_column': 'avg_common_rate', 'y_label': 'Common Rate', 'output_filename': 'noise_power_common_rate.png'},
        ]
    },
    'radius_rate_bw': {
        'file_path': 'results/system_costs_radius_rate_bw.xlsx',
        'x_column': 'cell_radius',
        'x_label': 'Cell Radius (m)',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'cell_radius_bandwidth_cost.png'},
            {'y_column': 'avg_common_rate', 'y_label': 'Common Rate', 'output_filename': 'cell_radius_common_rate.png'},
        ]
    },
    'num_devices': {
        'file_path': 'results/system_costs_num_devices.xlsx',
        'x_column': 'num_users',
        'x_label': 'Number of AIoTs',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'num_devices_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'num_devices_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'num_devices_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'num_devices_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'num_devices_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Number of AIoTs in a RSMA group', 'output_filename': 'num_devices_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'num_devices_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'num_devices_CR_mismatch.png'},
        ]
    },
    'dropout_penalty': {
        'file_path': 'results/system_costs_dropout_penalty.xlsx',
        'x_column': 'dropout_penalty',
        'x_label': 'Dropout Penalty',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'dropout_penalty_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'dropout_penalty_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'dropout_penalty_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'dropout_penalty_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'dropout_penalty_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'dropout_penalty_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'dropout_penalty_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'dropout_penalty_CR_mismatch.png'},
        ]
    },
    'num_edge_servers': {
        'file_path': 'results/system_costs_num_edge_server.xlsx',
        'x_column': 'num_edge_server',
        'x_label': 'Number of Edge Servers',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'num_edge_servers_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'num_edge_servers_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'num_edge_servers_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'num_edge_servers_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'num_edge_servers_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'num_edge_servers_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'num_edge_servers_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'num_edge_servers_CR_mismatch.png'},
        ]
    },
    'training_accuracy_mnist': {
        'file_path': 'results/final_results/accuracy_results_mnist.xlsx',
        'x_column': 'Epoch',
        'x_label': 'Epoch',
        'plots_to_generate': [
            {'y_column': 'Training_Accuracy', 'y_label': 'Training Accuracy', 'output_filename': 'training_accuracy.png'},
            {'y_column': 'Testing_Accuracy', 'y_label': 'Testing Accuracy', 'output_filename': 'testing_accuracy.png'},
        ]
    },
    'training_accuracy_cifar': {
        'file_path': 'results/final_results/accuracy_results_cifar.xlsx',
        'x_column': 'Epoch',
        'x_label': 'Epoch',
        'plots_to_generate': [
            {'y_column': 'Training_Accuracy', 'y_label': 'Training Accuracy', 'output_filename': 'training_accuracy.png'},
            {'y_column': 'Testing_Accuracy', 'y_label': 'Testing Accuracy', 'output_filename': 'testing_accuracy.png'},
        ]
    },
    'dropout_penalty_accuracy_mnist': {
        'file_path': 'results/final_results/dropout_penalty_accuracy_results_mnist.xlsx',
        'x_column': 'dropout_penalty',
        'x_label': 'Dropout Penalty',
        'plots_to_generate': [
            {'y_column': 'Training_Accuracy', 'y_label': 'Training Accuracy', 'output_filename': 'dropout_penalty_accuracy_mnist_training_accuracy.png'},
            {'y_column': 'Testing_Accuracy', 'y_label': 'Testing Accuracy', 'output_filename': 'dropout_penalty_accuracy_mnist_testing_accuracy.png'},
        ]
    },
    'dropout_penalty_accuracy_cifar': {
        'file_path': 'results/final_results/dropout_penalty_accuracy_results_cifar.xlsx',
        'x_column': 'dropout_penalty',
        'x_label': 'Dropout Penalty',
        'plots_to_generate': [
            {'y_column': 'Testing_Accuracy', 'y_label': 'Testing Accuracy', 'output_filename': 'dropout_penalty_accuracy_cifar_testing_accuracy.png'},
        ]
    },
    'num_devices_single_cell':{
        'file_path': 'results/final_results/system_costs_num_devices_single_cell.xlsx',
        'x_column': 'num_devices',
        'x_label': 'Number of AIoTs',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'num_devices_single_cell_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'num_devices_single_cell_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'num_devices_single_cell_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'num_devices_single_cell_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'num_devices_single_cell_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Number of AIoTs in a RSMA group', 'output_filename': 'num_devices_single_cell_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'num_devices_single_cell_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'num_devices_single_cell_CR_mismatch.png'},
        ]
    },
    'time_threshold_single_cell':{
        'file_path': 'results/final_results/system_costs_time_threshold_single_cell.xlsx',
        'x_column': 'time_threshold',
        'x_label': 'Time Threshold',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'time_threshold_single_cell_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'time_threshold_single_cell_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'time_threshold_single_cell_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'time_threshold_single_cell_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'time_threshold_single_cell_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'time_threshold_single_cell_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'time_threshold_single_cell_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'time_threshold_single_cell_CR_mismatch.png'},
        ]
    },
    'dropout_penalty_single_cell':{
        'file_path': 'results/final_results/system_costs_dropout_penalty_single_cell.xlsx',
        'x_column': 'dropout_penalty',
        'x_label': 'Dropout Penalty',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Bandwidth Cost', 'output_filename': 'dropout_penalty_single_cell_bandwidth_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Computation Cost', 'output_filename': 'dropout_penalty_single_cell_comp_cost.png'},
            {'y_column': 'avg_dropout_cost', 'y_label': 'Penalty Cost', 'output_filename': 'dropout_penalty_single_cell_penalty_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Total Cost', 'output_filename': 'dropout_penalty_single_cell_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Dropout Rate', 'output_filename': 'dropout_penalty_single_cell_dropout_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Selected Devices', 'output_filename': 'dropout_penalty_single_cell_num_selected_devices.png'},
            {'y_column': 'avg_sum_rate', 'y_label': 'Sum Rate', 'output_filename': 'dropout_penalty_single_cell_sum_rate.png'},
            {'y_column': 'avg_CR_mismatch', 'y_label': 'CR Mismatch', 'output_filename': 'dropout_penalty_single_cell_CR_mismatch.png'},
        ]
    }
}

def plot_graph(df, x_col, y_col, x_label, y_label, output_filename):
    """
    A generic plotting function
    """
    plot_df = df.copy()

    colors = ['limegreen', 'darkorange', 'crimson', 'royalblue', 'indigo', 'darkcyan', 'saddlebrown']
    markers = ['o', 's', 'd', '^', 'v', 'P', '*']
    linestyles = ['-', '--', '-.', ':', (0, (3, 5, 1, 5)), (0, (5, 5)), (0, (3, 1, 1, 1))]
    baselines = plot_df['algo'].unique()

    # Global font settings
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['legend.fontsize'] = 12

    # ================== 1. 針對 Accuracy 的特殊圖表 ==================
    if x_col == 'dropout_penalty' and (y_col == 'Training_Accuracy' or y_col == 'Testing_Accuracy'):
        plt.figure(figsize=(12, 5))
        x_values = plot_df[x_col].unique()
        x = np.arange(len(x_values))
        width = 0.15
        baseline_accuracy = 53.01
        for i, baseline in enumerate(baselines):
            data = plot_df[plot_df['algo'] == baseline]
            plt.bar(x + i*width, data[y_col], width, label=baseline, color=colors[i % len(colors)])
        plt.axhline(y=baseline_accuracy, color='red', linestyle='--', linewidth=2, label=f'Baseline ({baseline_accuracy}%)')
        for x_idx, x_val in enumerate(x_values):
            x_data = plot_df[plot_df[x_col] == x_val]
            mdsgd_data = x_data[x_data['algo'] == 'MDSGD']
            if not mdsgd_data.empty:
                mdsgd_accuracy = mdsgd_data[y_col].iloc[0]
                other_baselines = x_data[x_data['algo'] != 'MDSGD']
                if not other_baselines.empty:
                    best_baseline_accuracy = other_baselines[y_col].max()
                    accuracy_gap = mdsgd_accuracy - best_baseline_accuracy
                    max_height = x_data[y_col].max()
                    annotation_y = max_height + 2
                    plt.annotate(f'{accuracy_gap:+.1f}%', 
                                 xy=(x[x_idx] + width*2, annotation_y),
                                 xytext=(0, 0), textcoords='offset points',
                                 ha='center', va='bottom', fontsize=12, fontweight='bold',
                                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        plt.xlabel(x_label, fontsize=22, fontweight='bold')
        plt.ylabel("Accuracy", fontsize=22, fontweight='bold')
        plt.xticks(x + width*2, x_values, fontsize=22, fontweight='bold')
        plt.yticks(fontsize=22, fontweight='bold')
        plt.legend(fontsize=14, bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
        plt.tight_layout()
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Successfully saved figure: {output_filename}") 
        plt.close()
        return
    
    # ================== 2. 其他所有正常折線圖 (包含 Sum Rate 等) ==================
    else:
        plt.figure(figsize=(6, 5))
        for i, baseline in enumerate(baselines):
            data = plot_df[plot_df['algo'] == baseline]
            if 'Epoch' in x_col:
                plt.plot(data[x_col], data[y_col], label=baseline, color=colors[i % len(colors)],
                         linestyle=linestyles[i % len(linestyles)], linewidth=2)
            else:
                plt.plot(data[x_col], data[y_col], label=baseline, color=colors[i % len(colors)],
                         marker=markers[i % len(markers)], linestyle=linestyles[i % len(linestyles)], markersize=8, linewidth=2)

        plt.xlabel(x_label, fontsize=22, fontweight='bold')
        plt.ylabel(y_label, fontsize=22, fontweight='bold')
        plt.xticks(fontsize=22, fontweight='bold')
        plt.yticks(fontsize=22, fontweight='bold')

        leg = plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), prop={'size': '14', 'family': 'Times New Roman'},
                         frameon=False, labelspacing=0, handletextpad=0.2, handlelength=1, columnspacing=0.5, ncol=3)
        leg.get_frame().set_linewidth(0.0)

        plt.grid(True, linestyle='--', linewidth=0.7)
        plt.tight_layout(rect=[0, 0, 1, 0.9])

        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Successfully saved figure: {output_filename}")
        plt.close()

# Main Program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate plots based on the specified metric from the corresponding xlsx/csv file.")
    parser.add_argument(
        '--metric', 
        type=str, 
        required=True, 
        choices=PLOT_CONFIGS.keys(),
        help=f"Choose the type of plot to generate. Available options: {list(PLOT_CONFIGS.keys())}"
    )
    args = parser.parse_args()

    metric_config = PLOT_CONFIGS[args.metric]
    file_path = metric_config['file_path']
    x_column = metric_config['x_column']
    x_label = metric_config['x_label']
    
    try:
        main_df = pd.read_excel(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found. Please check if the file exists in the same directory.")
        sys.exit(1)

    for plot_info in metric_config['plots_to_generate']:
        if 'training_accuracy' in args.metric:
            for dropout_penalty in main_df['Dropout Penalty'].unique():
                data = main_df[main_df['Dropout Penalty'] == dropout_penalty]
                plot_graph(
                    df=data,
                    x_col=x_column,
                    y_col=plot_info['y_column'],
                    x_label=x_label,
                    y_label=plot_info['y_label'],
                    output_filename=f"results/figures/{args.metric}/{plot_info['output_filename']}_{dropout_penalty}.png"
                )
        else:
            plot_graph(
                df=main_df,
                x_col=x_column,
                y_col=plot_info['y_column'],
                x_label=x_label,
                y_label=plot_info['y_label'],
                output_filename=f"results/figures/{args.metric}/{plot_info['output_filename']}"
            )