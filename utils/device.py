class Device:
    def __init__(self, device_id, association_map, data_idxs, dataset, drop_rate, drop_mask, args):
        self.id = device_id
        self.channel_gain = association_map['channel_gains']
        self.data_idxs = data_idxs
        self.data_quantity = len(data_idxs)
        self.dataset = dataset
        self.data_class_list = self.compute_class_list(dataset, args)
        self.drop_rate = drop_rate
        self.drop_mask = drop_mask
        self.selected = -1
        self.group_idx = -1
        self.connected_edge_server_ids = association_map['connected_edge_server_ids']
        self.pvt_pow = 0
        self.cmn_pow = 0
        self.pvt_precoder = None
        self.cmn_precoder = None
        self.pvt_rate = 0
        self.cmn_rate = 0


    def compute_class_list(self, dataset, args):
        # Initialize a list to store count of samples for each class
        class_distribution = [0] * args.num_classes
        
        # Count samples for each class
        for _, label in dataset:
            class_distribution[label] += 1
            
        return class_distribution