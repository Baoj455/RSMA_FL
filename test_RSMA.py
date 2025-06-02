import numpy as np
from utils.RSMA import cal_sig_power, rate_mapping, zero_forcing_precoder
from utils.multi_cell import compute_spatial_correlation

def test_RSMA():
    # Test case setup
    num_devices = 8
    num_antennas = 8
    power_per_device = 50
    power_ratio = 0.4
    noise_power = 8.004e-14
    
    # Generate random channel gains for testing
    # np.random.seed(0)
    H = [np.random.randn(num_antennas) + 1j*np.random.randn(num_antennas) for _ in range(num_devices)]
    P = zero_forcing_precoder(H)
    print(f"P: {P}, shape: {P.shape}")
    P_normalized = []
    for i, p in enumerate(P):
        P_normalized.append(p / np.linalg.norm(p))

        # print(f"P and abs: {P[i]} and {np.linalg.norm(P[i])}")
        # print(f"P_normalized and abs: {P_normalized[i]} and {np.linalg.norm(P_normalized[i])}")


    # print(f"Spatial correlation: {compute_spatial_correlation(H[0], H[1])}")
    for i in range(num_devices):
        print(f"Channel strength: {np.linalg.norm(H[i])}")
    
    # Test both separate and grouped scenarios
    print("Scenario 1: Devices in separate groups")
    
    # Calculate rates when devices are in separate groups (only private signals)
    print("\nData rates when devices are separate:")
    for i in range(num_devices):
        pvt_pow = power_per_device
        pvt_precoder = P_normalized[i] * np.sqrt(pvt_pow)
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
    
    # Calculate private precoders
    for i in range(num_devices):
        pvt_precoder = P_normalized[i] * np.sqrt(pvt_pow)
        private_precoder.append(pvt_precoder)
    
    # # Calculate common precoder using SVD
    # H_matrix = np.array(H)
    # print(f"H_matrix: {H_matrix}, shape: {H_matrix.shape}")
    # _, _, V = np.linalg.svd(H_matrix)
    # v1 = V.conj().T[:, 0]  # Using first right singular vector

    # print(f"v1: {v1}, shape: {v1.shape}")
    
    # # Normalize common precoder based on common power
    # norm_factor_cmn = np.sqrt(cmn_pow) / np.linalg.norm(v1)
    # cmn_precoder = v1 * norm_factor_cmn

    common_precoder = 1 / np.sqrt(num_devices * num_antennas) * sum(H[i] for i in range(num_devices))
    common_precoder = np.sqrt(cmn_pow) * common_precoder / np.linalg.norm(common_precoder)
    print(f"common_precoder: {common_precoder}, shape: {common_precoder.shape}")

    
    # Calculate private rates
    for i in range(num_devices):
        private_power = cal_sig_power(H[i], private_precoder[i])
        interference = sum(cal_sig_power(H[i], private_precoder[j]) for j in range(num_devices) if j != i)
        SINR = private_power / (interference + noise_power)
        rate = rate_mapping(SINR)
        private_rate.append(rate)




    for i in range(num_devices):
        common_power = cal_sig_power(H[i], common_precoder)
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


    # check private stream ZF precoder 
    for i in range(num_devices):
        for j in range(num_devices):
            interference = cal_sig_power(H[i], P_normalized[j])
            if i != j:
                print(f"Interference from user {j} to user {i}: {np.abs(interference)}")

    # check common stream SVD precoder
    # for i in range(num_devices):
    #     interference = cal_sig_power(H[i], cmn_precoder)
    #     print(f"Interference from user {i} to user {j}: {np.abs(interference)}")



def test_ZF_precoder():
    num_devices = 2
    num_antennas = 4

    H = [np.random.randn(num_antennas) + 1j*np.random.randn(num_antennas) for _ in range(num_devices)]
    H_matrix = np.array(H).T
    print(f"H: {H}, shape: {H[0].shape}")
    print(f"H_matrix: {H_matrix}, shape: {H_matrix.shape}")
    
    HH_inv = np.linalg.inv(np.conjugate(H_matrix.T) @ H_matrix)
    P_zf = H_matrix @ HH_inv
    print(f"P_zf: {P_zf}, shape: {P_zf.shape}")

    print(f"Interference from user 0 to user 1: {np.abs(np.vdot(H[0], P_zf[:, 1]))}")
    print(f"Interference from user 1 to user 0: {np.abs(np.vdot(H[1], P_zf[:, 0]))}")




if __name__ == "__main__":
    test_RSMA()