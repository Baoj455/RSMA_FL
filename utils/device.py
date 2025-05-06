class Device:
    def __init__(self, device_id, data_idxs, dataset, drop_rate, drop_mask):
        self.id = device_id
        self.channel_gain = {}
        self.data_idxs = data_idxs
        self.data_quantity = len(data_idxs)
        self.dataset = dataset
        self.data_class_dist = self.compute_class_dist(dataset)
        self.drop_rate = drop_rate
        self.drop_mask = drop_mask



    def compute_class_dist(self, dataset):
        return
