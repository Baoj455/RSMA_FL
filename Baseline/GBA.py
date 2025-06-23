from utils.device import Device
from utils.edge_server import EdgeServer
import numpy as np

def GBA(devices: list[Device], edge_servers: list[EdgeServer], class_proportions: list[float], args):
    # 1. Initialize the group 