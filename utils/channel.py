from options import args_parser



args = args_parser()

class channel:
    def __init__(self, radius = 300):
        self.distance = np.random.uniform(args.deploy, radius)
        noise = 3.98e-21


    def path_loss(self, distance):
        """路徑損耗模型"""
        # PL = 128.1 + 37.6 * math.log10(distance)  # 根據提供的路徑損耗公式計算dB (太大)
        PL = 50 + 15 * math.log10(distance)  # 根據提供的路徑損耗公式計算dB
        return PL
    
    def shadow(self):
        """產生陰影效應，使用高斯分佈"""
        shadowing_dB = np.random.normal(0, 1)  # 平均為0，標準差為8 dB
        return shadowing_dB
    
    def channel_gain(self, distance):
        """計算信道增益"""
        # Pass loss in Watt
        PL_k = 10 ** (self.path_loss(distance) / 10)  # 轉換為線性單位

        # Shadowing in Watt
        shadowing = 10 ** (self.shadow() / 10)

        # Total loss cause by path loss and shadowing
        loss = PL_k * shadowing

        # 計算小尺度衰落（複數高斯分佈）
        g_k = np.random.normal(0, 1, config['num_antennas']) + 1j * np.random.normal(0, 1, config['num_antennas'])
        # 計算信道增益
        h_k = g_k / loss
        return h_k

    # def create_dropmask(self, droprate):
    #     self.dropmask = []
    #     # Transfer the importance score matrix into dropout order matrix
    #     order_matrix = importance_score2order(self.importance)
    #     # Determine the number of dropout parameters
    #     drop = neuron2parameters(droprate)
    #     for layer in range(len(self.fc)):
    #         flat_order_matrix = order_matrix[layer].flatten()
    #         flat_order_matrix =  flat_order_matrix > math.ceil(flat_order_matrix.size * drop)
    #         self.dropmask.append(flat_order_matrix)
    #     # 將 bool matrix 轉換成 binary matrix    
    #     self.dropmask = [[int(val) for val in sublist] for sublist in self.dropmask]
    #     # 再轉成 np.array
    #     self.dropmask = [np.array(sublist) for sublist in self.dropmask]
    #     for layer in range(len(self.dropmask)):
    #         self.dropmask[layer] = self.dropmask[layer].reshape(order_matrix[layer].shape)
    #     #print(self.dropmask)
    
    # def find_fc(self, model):
    #     fc = []
    #     for layer in model.children():
    #         if isinstance(layer, torch.nn.Linear):
    #             fc.append(layer)
    #     return fc
    

    # def dropout_fc_layers(self):
    #     """
    #     對模型中的全連接層應用 dropout.
        
    #     Args:
    #         fc_layers (list): 模型中的全連接層.
    #         dropmasks (list): 對應全連接層的 binary dropout masks (1 保留，0 丟棄).
        
    #     Returns:
    #         fc_layers_after_dropout (list): 應用 dropout 後的全連接層.
    #     """
    #     # 複製 fully connected layers，避免修改原來的模型
    #     fc_layers_after_dropout = copy.deepcopy(self.fc)
        
    #     for i, layer in enumerate(fc_layers_after_dropout):
    #         # 獲取權重
    #         weight = layer.weight.data  # PyTorch tensor
    #         bias = layer.bias.data

    #         # 將 dropmasks reshape 成與 weight 相同的形狀
    #         dropmask_tensor = torch.tensor(self.dropmask[i], dtype=weight.dtype, device=weight.device)
            
    #         # 假設 dropout mask 是一維的，將其 reshape 為與 weight 相同的形狀
    #         if dropmask_tensor.numel() == weight.numel():  # 確保元素數量匹配
    #             dropmask_tensor = dropmask_tensor.view_as(weight)  # reshape 為 weight 的形狀
            
    #         # 根據對應的 dropout mask 進行 element-wise 相乘
    #         weight_after_dropout = weight * dropmask_tensor

    #         # 更新 layer 的權重
    #         layer.weight.data = weight_after_dropout

    #     self.fc = fc_layers_after_dropout


    # def cal_importance_score(self):
    #     importance_score = 0
    #     for l in range(len(self.importance)):
    #         self.dropmask[l] = self.dropmask[l].reshape(self.importance[l].shape)
    #         importance_score += np.sum(self.importance[l] * self.dropmask[l])
    #     return importance_score





        


