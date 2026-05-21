import networkx as nx
import numpy as np

def generate_social_weight_matrix(num_users, m=2, seed=None, connection_prob=None):
    """
    生成社交網路權重矩陣。

    若 `connection_prob` 為 None：使用 Barabási-Albert 模型（無尺度網路，原本的行為）。
    若 `connection_prob` 給定：使用 Erdős-Rényi 模型（每對節點以 p 機率連線），
        對應論文 [5] 描述的「each pair connected with probability p」。

    參數:
        num_users (int): AIoT 設備總數
        m (int): BA 模型的邊數（僅在 connection_prob=None 時使用）
        seed (int): 隨機種子
        connection_prob (float | None): ER 模型的連線機率，給定就切換到 ER

    回傳:
        numpy.ndarray (num_users, num_users) 對稱社交權重矩陣，對角線=1.0，
        有連線的邊權重 ∈ [0.1, 1.0]
    """
    if seed is not None:
        np.random.seed(seed)

    if connection_prob is not None:
        # ER 模型（對應論文做法，方便做 social density sweep）
        G = nx.erdos_renyi_graph(n=num_users, p=connection_prob, seed=seed)
    else:
        # BA 模型（保留原本行為）
        actual_m = min(m, num_users - 1) if num_users > 1 else 0
        G = nx.barabasi_albert_graph(n=num_users, m=actual_m, seed=seed)

    weight_matrix = np.zeros((num_users, num_users))

    for u, v in G.edges():
        weight = np.random.uniform(0.1, 1.0)
        weight_matrix[u][v] = weight
        weight_matrix[v][u] = weight

    for i in range(num_users):
        weight_matrix[i][i] = 1.0

    return weight_matrix