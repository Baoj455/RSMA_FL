import numpy as np

class Device:
    def __init__(self, device_id, association_map, data_idxs, dataset, drop_mask, model, args):
        self.id = device_id
        self.channel_gain = association_map['channel_gains']
        self.data_idxs = data_idxs
        self.data_quantity = len(data_idxs)
        self.dataset = dataset
        self.data_class_list = self.compute_class_list(dataset, args)
        self.drop_rate = 0.0
        self.drop_mask = drop_mask
        self.different_drop_rate_masks = {}
        self.selected = -1
        self.group_idx = -1
        self.connected_edge_server_ids = association_map['connected_edge_server_ids']
        self.pvt_pow = 0
        self.cmn_pow = 0
        self.pvt_precoder = None
        self.cmn_precoder = None
        self.pvt_rate = 0
        self.cmn_rate = 0
        self.model = model
        self.comp_capability = np.random.randint(1, 11) * 1e12 # Computation capability (TFlops/s)
        self.cmn_part = self.drop_mask
        self.pvt_part = self.drop_mask


    def compute_class_list(self, dataset, args):
        # Initialize a list to store count of samples for each class
        class_distribution = [0] * args.num_classes
        
        # Count samples for each class
        for _, label in dataset:
            class_distribution[label] += 1
            
        return class_distribution
        
