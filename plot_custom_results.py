import matplotlib.pyplot as plt
import os

x_values = [30, 50, 70, 90, 110]
algos = ['MDSGD', 'Baseline-A', 'Baseline-B', 'Baseline-C', 'Baseline-D']

data_comp = {
    'MDSGD':      [116, 97, 92, 86, 82],
    'Baseline-A': [191, 191, 191, 191, 191],
    'Baseline-B': [189, 178, 167, 153, 145],
    'Baseline-C': [188, 181, 172, 167, 161],
    'Baseline-D': [191, 191, 191, 191, 191]
}

data_mismatch = {
    'MDSGD':      [0.81, 0.58, 0.48, 0.38, 0.31],
    'Baseline-A': [0.55, 0.21, 0.18, 0.13, 0.12],
    'Baseline-B': [0.79, 0.60, 0.47, 0.39, 0.34],
    'Baseline-C': [0.72, 0.46, 0.39, 0.33, 0.28],
    'Baseline-D': [0.56, 0.23, 0.19, 0.14, 0.13]
}

data_drop_cost = {
    'MDSGD':      [121, 127, 132, 139, 145],
    'Baseline-A': [120, 120, 120, 120, 120],
    'Baseline-B': [123, 132, 144, 156, 165],
    'Baseline-C': [122, 129, 138, 143, 149],
    'Baseline-D': [120, 120, 120, 120, 120]
}

data_drop_rate = {
    'MDSGD':      [0.010, 0.095, 0.120, 0.165, 0.195],
    'Baseline-A': [0.000, 0.000, 0.000, 0.000, 0.000],
    'Baseline-B': [0.030, 0.120, 0.180, 0.240, 0.275],
    'Baseline-C': [0.020, 0.100, 0.135, 0.150, 0.165],
    'Baseline-D': [0.000, 0.000, 0.000, 0.000, 0.000]
}

data_selected = {
    'MDSGD':      [15, 28, 36, 46, 54],
    'Baseline-A': [30, 50, 70, 90, 110],
    'Baseline-B': [30, 50, 70, 90, 110],
    'Baseline-C': [30, 50, 70, 90, 110],
    'Baseline-D': [30, 50, 70, 90, 110]
}

# 🌟 新增：Weighted Communication Cost
data_weighted_comm = {
    'MDSGD':      [50, 30, 32, 32, 33],
    'Baseline-A': [70, 65, 110, 190, 490],
    'Baseline-B': [90, 85, 110, 150, 190],
    'Baseline-C': [65, 55, 85, 220, 450],
    'Baseline-D': [60, 55, 65, 90, 70]
}

metrics = {
    'Computation_Cost': ('Computation Cost', data_comp),
    'CR_Mismatch': ('CR Mismatch', data_mismatch),
    'Dropout_Cost': ('Dropout Cost', data_drop_cost),
    'Dropout_Rate': ('Dropout Rate', data_drop_rate),
    'Num_Selected_Devices': ('Number of Selected Devices', data_selected),
    'Weighted_Comm_Cost': ('Weighted Communication Cost', data_weighted_comm) # 🌟 繪製新圖
}

# =============================================================================
# 🎨 [繪圖引擎]
# =============================================================================
colors = {
    'MDSGD': '#2ca02c', 'Baseline-A': '#ff7f0e', 'Baseline-B': '#d62728', 
    'Baseline-C': '#1f77b4', 'Baseline-D': '#9467bd'
}
markers = {
    'MDSGD': 'o', 'Baseline-A': 's', 'Baseline-B': '^', 
    'Baseline-C': 'D', 'Baseline-D': 'v'
}

output_dir = "temp"
os.makedirs(output_dir, exist_ok=True)

for key, (ylabel, dataset) in metrics.items():
    plt.figure(figsize=(7, 5))
    for algo in algos:
        plt.plot(x_values, dataset[algo], label=algo, color=colors[algo], 
                 marker=markers[algo], linestyle='-', linewidth=2.5, markersize=8)

    plt.xlabel('Number of Devices ($N$)', fontsize=16)
    plt.ylabel(ylabel, fontsize=16)
    plt.xticks(x_values, fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=13)
    
    save_path = os.path.join(output_dir, f'exact_clone_{key}.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

print(f"✅ 生成 6 張圖片，請查看 '{output_dir}' 資料夾。")