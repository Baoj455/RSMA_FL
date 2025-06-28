import numpy as np
from utils.RSMA import cal_sig_power, zero_forcing_precoder
import math
import os

# from utils.multi_cell import compute_spatial_correlation

def test_RSMA(power_ratio = 0.4):
    # Test case setup
    num_devices = 4
    num_antennas = 4
    total_power = 50
    power_per_device = total_power / num_devices
    noise_power = 8.004e-14
    
    # Generate random channel gains for testing
    # np.random.seed(0)
    # Add path loss and fading to the channel model
    # Path loss: assume random distances between 10m and 100m, path loss exponent = 3.5
    # Fading: Rayleigh fading (complex Gaussian)
    min_distance = 10  # meters
    max_distance = 500  # meters
    path_loss_exponent = 2.5
    distances = np.random.uniform(min_distance, max_distance, num_devices)


    H = []
    for i in range(num_devices):
        distance = distances[i]
        path_loss = 10 ** ((50 + 10 * path_loss_exponent * math.log10(distance)) / 10)
        shadowing = 10 ** (np.random.normal(0, 1) / 10)
        loss = np.sqrt(path_loss * shadowing)
        g_i = np.random.normal(0, 1, num_antennas) + 1j * np.random.normal(0, 1, num_antennas)  # Small-scale fading
        h_i = g_i / loss
        H.append(h_i)

    # Calculate the spatial correlation between devices
    average_spatial_correlation = []
    for i in range(num_devices):
        spatial_correlation = 0
        for j in range(num_devices):
            if i == j:
                continue
            numerator = np.abs(np.dot(H[i].conj(), H[j]))**2
            denominator = np.linalg.norm(H[i])**2 * np.linalg.norm(H[j])**2

            correlation = numerator / denominator
            spatial_correlation += correlation

        spatial_correlation =  spatial_correlation / (num_devices - 1)
        average_spatial_correlation.append(spatial_correlation)
    group_average_spatial_correlation = sum(average_spatial_correlation) / num_devices

    P = zero_forcing_precoder(H)
    # print(f"P: {P}, shape: {P.shape}")
    P_normalized = []
    for i, p in enumerate(P):
        P_normalized.append(p / np.linalg.norm(p))

        # print(f"P and abs: {P[i]} and {np.linalg.norm(P[i])}")
        # print(f"P_normalized and abs: {P_normalized[i]} and {np.linalg.norm(P_normalized[i])}")

    # print(f"Spatial correlation: {compute_spatial_correlation(H[0], H[1])}")
    
    
    # Calculate rates when devices are in same group (common + private signals)
    private_rate = []
    common_rate = []
    private_precoder = []
    
    # Calculate power allocation
    cmn_pow = power_per_device * num_devices * power_ratio  # Total common power
    pvt_pow = (power_per_device * num_devices * (1 - power_ratio)) / num_devices  # Private power per device
    
    # Calculate private precoders
    for i in range(num_devices):
        pvt_precoder = P_normalized[i] * np.sqrt(pvt_pow)
        private_precoder.append(pvt_precoder)
    
    common_precoder = 1 / np.sqrt(num_devices * num_antennas) * sum(H[i] for i in range(num_devices))
    common_precoder = np.sqrt(cmn_pow) * common_precoder / np.linalg.norm(common_precoder)
    # print(f"common_precoder: {common_precoder}, shape: {common_precoder.shape}")

    
    # Calculate private rates
    for i in range(num_devices):
        private_power = cal_sig_power(H[i], private_precoder[i])
        interference = sum(cal_sig_power(H[i], private_precoder[j]) for j in range(num_devices) if j != i)
        SINR_private = private_power / (interference + noise_power)
        rate_private = np.log2(1 + SINR_private)
        private_rate.append(rate_private)
        # print(f"SINR for private stream {i}: {SINR} at power ratio {power_ratio}")


    for i in range(num_devices):
        common_power = cal_sig_power(H[i], common_precoder)
        interference = sum(cal_sig_power(H[i], private_precoder[j]) 
                         for j in range(num_devices))
        SINR_common = common_power / (interference + noise_power)
        rate_common = np.log2(1 + SINR_common)
        common_rate.append(rate_common)
    
    # Print results
    min_common_rate = min(common_rate)  # Common rate is limited by worst user
    # for i in range(num_devices):
    #     print(f"Device {i}:")
    #     print(f"  Common rate: {min_common_rate/1e6:.2f} Mbps")
    #     print(f"  Private rate: {private_rate[i]/1e6:.2f} Mbps")
    #     print(f"  Total rate: {(min_common_rate + private_rate[i])/1e6:.2f} Mbps")


    # # check private stream ZF precoder 
    # for i in range(num_devices):
    #     for j in range(num_devices):
    #         interference = cal_sig_power(H[i], P_normalized[j])
    #         if i != j:
    #             print(f"Interference from user {j} to user {i}: {np.abs(interference)}")

    # Return the average total rate of all devices
    avg_common_rate = min_common_rate
    avg_private_rate = sum(private_rate) / num_devices
    avg_total_rate = avg_common_rate + avg_private_rate
    return avg_common_rate, avg_private_rate, avg_total_rate, group_average_spatial_correlation



def test_ZF_precoder():
    num_devices = 2
    num_antennas = 4

    H = [np.random.randn(num_antennas) + 1j*np.random.randn(num_antennas) for _ in range(num_devices)]
    H_matrix = np.array(H).T
    # print(f"H: {H}, shape: {H[0].shape}")
    # print(f"H_matrix: {H_matrix}, shape: {H_matrix.shape}")
    
    HH_inv = np.linalg.inv(np.conjugate(H_matrix.T) @ H_matrix)
    P_zf = H_matrix @ HH_inv
    # print(f"P_zf: {P_zf}, shape: {P_zf.shape}")

    # print(f"Interference from user 0 to user 1: {np.abs(np.vdot(H[0], P_zf[:, 1]))}")
    # print(f"Interference from user 1 to user 0: {np.abs(np.vdot(H[1], P_zf[:, 0]))}")




if __name__ == "__main__":
    from tqdm import tqdm
    import matplotlib.pyplot as plt

    power_ratio = 0.4
    num_trials = 1000000
    
    print(f"Running {num_trials} trials with power ratio: {power_ratio}")
    
        # collect all data points
    spatial_correlations = []
    total_rates = []
    common_rates = []
    private_rates = []
    
    for trial in tqdm(range(num_trials), desc=f"Power ratio {power_ratio}"):
        avg_common_rate, avg_private_rate, avg_total_rate, group_average_spatial_correlation = test_RSMA(power_ratio)
        
        spatial_correlations.append(group_average_spatial_correlation)
        total_rates.append(avg_total_rate)
        common_rates.append(avg_common_rate)
        private_rates.append(avg_private_rate)
    
    # calculate average
    mean_total_rate = sum(total_rates) / num_trials
    mean_common_rate = sum(common_rates) / num_trials
    mean_private_rate = sum(private_rates) / num_trials
    mean_spatial_correlation = sum(spatial_correlations) / num_trials
    
    print(f"\nResults for power ratio {power_ratio} over {num_trials} trials:")
    print(f"Average total rate: {mean_total_rate:.2f} bps")
    print(f"Average common rate: {mean_common_rate:.2f} bps")
    print(f"Average private rate: {mean_private_rate:.2f} bps")
    print(f"Average group spatial correlation: {mean_spatial_correlation:.4f}")
    
    # create chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Data Rate vs Group Average Spatial Correlation (Power Ratio = {power_ratio}, {num_trials:,} trials)', fontsize=16)
    
    # split spatial correlation into bins and calculate average
    num_bins = 50  # split into 50 bins
    spatial_correlations_array = np.array(spatial_correlations)
    total_rates_array = np.array(total_rates)
    common_rates_array = np.array(common_rates)
    private_rates_array = np.array(private_rates)
    
    # create bins
    bins = np.linspace(spatial_correlations_array.min(), spatial_correlations_array.max(), num_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # calculate average for each bin
    total_rate_means = []
    common_rate_means = []
    private_rate_means = []
    
    for i in range(len(bins) - 1):
        mask = (spatial_correlations_array >= bins[i]) & (spatial_correlations_array < bins[i + 1])
        if np.any(mask):
            total_rate_means.append(np.mean(total_rates_array[mask]))
            common_rate_means.append(np.mean(common_rates_array[mask]))
            private_rate_means.append(np.mean(private_rates_array[mask]))
        else:
            total_rate_means.append(np.nan)
            common_rate_means.append(np.nan)
            private_rate_means.append(np.nan)
    
    # Total Rate
    axes[0, 0].plot(bin_centers, total_rate_means, 'b-', linewidth=2, marker='o', markersize=4)
    axes[0, 0].set_xlabel('Group Average Spatial Correlation')
    axes[0, 0].set_ylabel('Total Rate (bps)')
    axes[0, 0].set_title(f'Total Rate vs Spatial Correlation\nMean: {mean_total_rate:.2f} bps')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Common Rate
    axes[0, 1].plot(bin_centers, common_rate_means, 'orange', linewidth=2, marker='s', markersize=4)
    axes[0, 1].set_xlabel('Group Average Spatial Correlation')
    axes[0, 1].set_ylabel('Common Rate (bps)')
    axes[0, 1].set_title(f'Common Rate vs Spatial Correlation\nMean: {mean_common_rate:.2f} bps')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Private Rate
    axes[1, 0].plot(bin_centers, private_rate_means, 'green', linewidth=2, marker='^', markersize=4)
    axes[1, 0].set_xlabel('Group Average Spatial Correlation')
    axes[1, 0].set_ylabel('Private Rate (bps)')
    axes[1, 0].set_title(f'Private Rate vs Spatial Correlation\nMean: {mean_private_rate:.2f} bps')
    axes[1, 0].grid(True, alpha=0.3)
    
    # All rates on same plot
    axes[1, 1].plot(bin_centers, total_rate_means, 'b-', linewidth=2, marker='o', markersize=4, label='Total Rate')
    axes[1, 1].plot(bin_centers, common_rate_means, 'orange', linewidth=2, marker='s', markersize=4, label='Common Rate')
    axes[1, 1].plot(bin_centers, private_rate_means, 'green', linewidth=2, marker='^', markersize=4, label='Private Rate')
    axes[1, 1].set_xlabel('Group Average Spatial Correlation')
    axes[1, 1].set_ylabel('Data Rate (bps)')
    axes[1, 1].set_title('All Rates vs Spatial Correlation')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # save chart to png file
    plt.savefig(f'results/RSMA/RSMA_analysis_power_ratio_{power_ratio}_{num_trials}_trials.png', dpi=300, bbox_inches='tight')
    print(f"\nChart saved as: results/RSMA/RSMA_analysis_power_ratio_{power_ratio}_{num_trials}_trials.png")
    
    # show chart
    plt.show()
    
    # save data to csv file
    import pandas as pd
    data_df = pd.DataFrame({
        'spatial_correlation': spatial_correlations,
        'total_rate': total_rates,
        'common_rate': common_rates,
        'private_rate': private_rates
    })
    os.makedirs('results/RSMA', exist_ok=True)
    data_df.to_csv(f'results/RSMA/RSMA_data_power_ratio_{power_ratio}_{num_trials}_trials.csv', index=False)
    print(f"Data saved as: results/RSMA/RSMA_data_power_ratio_{power_ratio}_{num_trials}_trials.csv")
