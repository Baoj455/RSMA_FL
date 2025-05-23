from utils.device import Device

class EdgeServer:
    def __init__(self, server_id, args, coverage):
        self.id = server_id
        self.devices = []
        self.args = args
        self.coverage = coverage
        self.group_set = None
         

    def add_device(self, device: Device):
        self.devices.append(device)

    def delete_device(self, device_id):
        try:
            device = next(d for d in self.devices if d.id == device_id)
            self.devices.remove(device)
            return True
        except StopIteration:
            return False

    def get_total_data_quantity(self): # get the total data quantity
        return sum(d.data_quantity for d in self.devices)
    
    def get_data_class_list(self, args): # get class distribution
        # Initialize list based on device's data_class_list length        
        
        data_class_list = [0] * args.num_classes

        for d in self.devices:
            for label, count in enumerate(d.data_class_list):
                data_class_list[label] += count
        
        return data_class_list


