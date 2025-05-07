class Device:
    def __init__(self, device_id, association_map, data_idxs, dataset, drop_rate, drop_mask):
        self.id = device_id
        self.channel_gain = self.compute_channel_gain(association_map)
        self.data_idxs = data_idxs
        self.data_quantity = len(data_idxs)
        self.dataset = dataset
        self.data_class_dist = self.compute_class_dist(dataset)
        self.drop_rate = drop_rate
        self.drop_mask = drop_mask



    def compute_class_dist(self, dataset):
        # Initialize a list to store count of samples for each class
        class_distribution = {}
        
        # Count samples for each class
        for _, label in dataset:
            if label not in class_distribution:
                class_distribution[label] = 0
            class_distribution[label] += 1
            
        # Convert dict to list where index represents class label
        max_label = max(class_distribution.keys())
        dist_list = [0] * (max_label + 1)
        for label, count in class_distribution.items():
            dist_list[label] = count
            
        return dist_list
    
    def compute_channel_gain(self, association_map):
        return
