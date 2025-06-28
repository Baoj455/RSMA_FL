import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
import sys

# Configuration Dictionary
PLOT_CONFIGS = {
    'time_threshold': {
        'file_path': 'results/final_results/system_costs_time_threshold.xlsx',
        'x_column': 'time_threshold',
        'x_label': 'Time Threshold',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Avg. Communication Cost', 'output_filename': 'time_avg_comm_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Avg. Computation Cost', 'output_filename': 'time_avg_comp_cost.png'},
            {'y_column': 'avg_drop_rate_cost', 'y_label': 'Avg. Drop Rate Cost', 'output_filename': 'time_avg_drop_rate_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Avg. Total Cost', 'output_filename': 'time_avg_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Avg. Drop Rate', 'output_filename': 'time_avg_drop_rate.png'},
        ]
    },
    'num_devices': {
        'file_path': 'results/final_results/system_costs_num_devices.xlsx',
        'x_column': 'num_devices',
        'x_label': 'Number of Devices',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Avg. Communication Cost', 'output_filename': 'num_avg_comm_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Avg. Computation Cost', 'output_filename': 'num_avg_comp_cost.png'},
            {'y_column': 'avg_drop_rate_cost', 'y_label': 'Avg. Drop Rate Cost', 'output_filename': 'num_avg_drop_rate_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Avg. Total Cost', 'output_filename': 'num_avg_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Avg. Drop Rate', 'output_filename': 'num_avg_drop_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Num. Selected Devices', 'output_filename': 'num_num_selected_devices.png'},
        ]
    },
    'dropout_penalty': {
        'file_path': 'results/final_results/system_costs_dropout_penalty.xlsx',
        'x_column': 'dropout_penalty',
        'x_label': 'Dropout Penalty',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Avg. Communication Cost', 'output_filename': 'dropout_avg_comm_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Avg. Computation Cost', 'output_filename': 'dropout_avg_comp_cost.png'},
            {'y_column': 'avg_drop_rate_cost', 'y_label': 'Avg. Drop Rate Cost', 'output_filename': 'dropout_avg_drop_rate_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Avg. Total Cost', 'output_filename': 'dropout_avg_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Avg. Drop Rate', 'output_filename': 'dropout_avg_drop_rate.png'},
        ]
    },
    'num_edge_server': {
        'file_path': 'results/final_results/system_costs_num_edge_server.xlsx',
        'x_column': 'num_edge_servers',
        'x_label': 'Number of Edge Servers',
        'plots_to_generate': [
            {'y_column': 'avg_communication_cost', 'y_label': 'Avg. Communication Cost', 'output_filename': 'num_edge_server_avg_comm_cost.png'},
            {'y_column': 'avg_computation_cost', 'y_label': 'Avg. Computation Cost', 'output_filename': 'num_edge_server_avg_comp_cost.png'},
            {'y_column': 'avg_drop_rate_cost', 'y_label': 'Avg. Drop Rate Cost', 'output_filename': 'num_edge_server_avg_drop_rate_cost.png'},
            {'y_column': 'avg_total_cost', 'y_label': 'Avg. Total Cost', 'output_filename': 'num_edge_server_avg_total_cost.png'},
            {'y_column': 'avg_drop_rate', 'y_label': 'Avg. Drop Rate', 'output_filename': 'num_edge_server_avg_drop_rate.png'},
            {'y_column': 'num_selected_devices', 'y_label': 'Num. Selected Devices', 'output_filename': 'num_edge_server_num_selected_devices.png'},
        ]
    }
}

def plot_graph(df, x_col, y_col, x_label, y_label, output_filename):
    """
    A generic plotting function
    """
    # Plot settings
    colors = ['limegreen', 'darkorange', 'crimson', 'royalblue', 'indigo']
    markers = ['o', 's', 'd', '^', 'v']
    linestyles = ['-', '--', '-.', ':', (0, (3, 5, 1, 5))]
    baselines = df['algo'].unique()

    # Global font settings
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['legend.fontsize'] = 12
    
    plt.figure(figsize=(6, 5))
    for i, baseline in enumerate(baselines):
        data = df[df['algo'] == baseline]
        plt.plot(data[x_col], data[y_col], label=baseline, color=colors[i % len(colors)],
                 marker=markers[i % len(markers)], linestyle=linestyles[i % len(linestyles)], markersize=6, linewidth=2)

    plt.xlabel(x_label, fontsize=22, fontweight='bold')
    plt.ylabel(y_label, fontsize=22, fontweight='bold')
    plt.xticks(fontsize=22, fontweight='bold')
    plt.yticks(fontsize=22, fontweight='bold')
    
    leg = plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), prop={'size': '14', 'family': 'Times New Roman'},
                     frameon=False, labelspacing=0, handletextpad=0.2, handlelength=1, columnspacing=0.5, ncol=3)
    leg.get_frame().set_linewidth(0.0)
    
    plt.grid(True, linestyle='--', linewidth=0.7)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    
    # Save figure
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Successfully saved figure: {output_filename}")
    plt.close() # Close figure to free memory

# Main Program
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate plots based on the specified metric from the corresponding xlsx/csv file.")
    parser.add_argument(
        '--metric', 
        type=str, 
        required=True, 
        choices=PLOT_CONFIGS.keys(), # Only allow user to choose from the defined keys
        help=f"Choose the type of plot to generate. Available options: {list(PLOT_CONFIGS.keys())}"
    )
    args = parser.parse_args()

    # Get the corresponding configuration from the configuration dictionary
    metric_config = PLOT_CONFIGS[args.metric]
    file_path = metric_config['file_path']
    x_column = metric_config['x_column']
    x_label = metric_config['x_label']
    
    # Read the corresponding file
    try:
        main_df = pd.read_excel(file_path)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found. Please check if the file exists in the same directory.")
        sys.exit(1) # Exit the program

    # Generate all the plots based on the configuration
    for plot_info in metric_config['plots_to_generate']:
        plot_graph(
            df=main_df,
            x_col=x_column,
            y_col=plot_info['y_column'],
            x_label=x_label,
            y_label=plot_info['y_label'],
            output_filename=f"results/figures/{args.metric}/{plot_info['output_filename']}"
        )