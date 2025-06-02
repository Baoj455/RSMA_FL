import numpy as np
from utils.RSMA import cal_sig_power, rate_mapping, zero_forcing_precoder
from utils.multi_cell import compute_spatial_correlation

def test_RSMA():
    # Test case setup
    num_devices = 2
    num_antennas = 4
    power_per_device = 50
    power_ratio = 0.5
    noise_power = 8.004e-14
    
    # Generate random channel gains for testing
    # np.random.seed(0)
    H = [np.random.randn(num_antennas) + 1j*np.random.randn(num_antennas) for _ in range(num_devices)]
    P = zero_forcing_precoder(H)
    P_normalized = []
    for p in P:
        P_normalized.append(p / np.linalg.norm(p))

    print(f"Spatial correlation: {compute_spatial_correlation(H[0], H[1])}")
    for i in range(num_devices):
        print(f"Channel strength: {np.linalg.norm(H[i])}")
    
    # Test both separate and grouped scenarios
    print("Scenario 1: Devices in separate groups")
    
    # Calculate rates when devices are in separate groups (only private signals)
    print("\nData rates when devices are separate:")
    for i in range(num_devices):
        pvt_pow = power_per_device
        norm_factor = np.sqrt(pvt_pow) / np.linalg.norm(P[i])
        pvt_precoder = P[i] * norm_factor
        private_power = cal_sig_power(H[i], pvt_precoder)
        SINR = private_power / (noise_power)
        rate = rate_mapping(SINR)
        print(f"Device {i} rate: {rate/1e6:.2f} Mbps")

    print("\nScenario 2: Devices in same group")
    
    # Calculate rates when devices are in same group (common + private signals)
    print("\nData rates when devices are grouped:")
    private_rate = []
    common_rate = []
    private_precoder = []
    
    # Calculate power allocation
    cmn_pow = power_per_device * num_devices * power_ratio  # Total common power
    pvt_pow = (power_per_device * num_devices * (1 - power_ratio)) / num_devices  # Private power per device
    
    # Calculate private precoders and rates
    for i in range(num_devices):
        norm_factor = np.sqrt(pvt_pow) / np.linalg.norm(P[i])
        pvt_precoder = P[i] * norm_factor
        private_precoder.append(pvt_precoder)
        
        private_power = cal_sig_power(H[i], pvt_precoder)
        interference = sum(cal_sig_power(H[i], private_precoder[j]) 
                         for j in range(len(private_precoder)) if j != i)
        SINR = private_power / (interference + noise_power)
        rate = rate_mapping(SINR)
        private_rate.append(rate)
    
    # Calculate common precoder using SVD
    H_matrix = np.array(H)
    _, _, V = np.linalg.svd(H_matrix)
    v1 = V.conj().T[:, 0]  # Using first right singular vector
    
    # Normalize common precoder based on common power
    norm_factor_cmn = np.sqrt(cmn_pow) / np.linalg.norm(v1)
    cmn_precoder = v1 * norm_factor_cmn
    
    # Calculate common rates
    for i in range(num_devices):
        common_power = cal_sig_power(H[i], cmn_precoder)
        interference = sum(cal_sig_power(H[i], private_precoder[j]) 
                         for j in range(num_devices))
        SINR_common = common_power / (interference + noise_power)
        rate_common = rate_mapping(SINR_common)
        common_rate.append(rate_common)
    
    # Print results
    min_common_rate = min(common_rate)  # Common rate is limited by worst user
    for i in range(num_devices):
        print(f"Device {i}:")
        print(f"  Common rate: {min_common_rate/1e6:.2f} Mbps")
        print(f"  Private rate: {private_rate[i]/1e6:.2f} Mbps")
        print(f"  Total rate: {(min_common_rate + private_rate[i])/1e6:.2f} Mbps")

if __name__ == "__main__":
    test_RSMA()