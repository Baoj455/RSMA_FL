from device import Device


class EdgeServer:
    def __init__(self, server_id):
        self.id = server_id
        self.devices = []

    def add_device(self, device: Device):
        self.devices.append(device)

    def delete_device(self, device_id):
        for i, d in enumerate(self.devices):
            if d.id == device_id:
                del self.devices[i]
                print("Success")
                return
        print("Device does not exist!")
        return


    def get_total_data_quantity(self): # get the total data quantity
        return sum(d.data_quantity for d in self.devices)
    
    def get_data_class_dist(self): # get class distribution
        data_class_dist = {}

        for d in self.devices:
            for label, count in d.data_class_dist.items():
                data_class_dist[label] += data_class_dist.gets(label, 0) + count
        
        return data_class_dist

