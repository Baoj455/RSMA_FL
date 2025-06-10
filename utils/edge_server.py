from utils.device import Device
from utils.dropout import update_group_cmn_pvt_part

class EdgeServer:
    def __init__(self, server_id, args, coverage):
        self.id = server_id
        self.devices = []
        self.args = args
        self.coverage = coverage
        self.group_set = []
         

    def add_device(self, device: Device, group_idx: int = -1):
        self.devices.append(device)
        device.selected = self.id
        if group_idx != -1:
            self.group_set[group_idx].append(device)
        device.group_idx = group_idx
        if group_idx != -1:
            # update common/private parts
            update_group_cmn_pvt_part(self.group_set[group_idx])

    def delete_device(self, device: Device):
        try:
            self.devices.remove(device)
            # Remove device from its group if it belongs to one
            if device.group_idx != -1:
                group_idx = device.group_idx
                self.group_set[group_idx].remove(device)
                # Remove empty group if no devices left
                if not self.group_set[group_idx]:
                    self.group_set.pop(group_idx)
                    # Update group indices for remaining devices
                    for d in self.devices:
                        if d.group_idx > group_idx:
                            d.group_idx -= 1
                # update common/private parts
                else:
                    update_group_cmn_pvt_part(self.group_set[group_idx])

                device.group_idx = -1
                device.selected = -1
            return True
        except ValueError:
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


