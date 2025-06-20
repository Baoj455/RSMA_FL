import numpy as np
from utils.RSMA import cal_sig_power, zero_forcing_precoder
import math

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
    return avg_common_rate, avg_private_rate, avg_total_rate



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

    power_ratios = [0.4, 0.6, 0.8, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99]
    avg_total_rates = []
    avg_common_rates = []
    avg_private_rates = []
    num_trials = 1000

    for power_ratio in power_ratios:
        print(f"\nTesting with power ratio: {power_ratio}")
        total_rate = 0.0
        total_common_rate = 0.0
        total_private_rate = 0.0
        for trial in tqdm(range(num_trials), desc=f"Power ratio {power_ratio}"):
            avg_common_rate, avg_private_rate, avg_total_rate = test_RSMA(power_ratio)
            total_rate += avg_total_rate
            total_common_rate += avg_common_rate
            total_private_rate += avg_private_rate
        mean_rate = total_rate / num_trials
        mean_common_rate = total_common_rate / num_trials
        mean_private_rate = total_private_rate / num_trials
        avg_total_rates.append(mean_rate)
        avg_common_rates.append(mean_common_rate)
        avg_private_rates.append(mean_private_rate)
        print(f"Average total rate for power ratio {power_ratio} over {num_trials} trials: {mean_rate:.2f} bps")
        print(f"Average common rate for power ratio {power_ratio} over {num_trials} trials: {mean_common_rate:.2f} bps")
        print(f"Average private rate for power ratio {power_ratio} over {num_trials} trials: {mean_private_rate:.2f} bps")

    print("\nSummary of average rates for each power ratio:")
    for pr, avg_rate, avg_common_rate, avg_private_rate in zip(power_ratios, avg_total_rates, avg_common_rates, avg_private_rates):
        print(f"Power ratio {pr}: total rate {avg_rate:.2f} bps, common rate {avg_common_rate:.2f} bps, private rate {avg_private_rate:.2f} bps")
