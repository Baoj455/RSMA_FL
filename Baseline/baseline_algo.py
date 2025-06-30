from Baseline.GBA import GBA
from Baseline.SGG import SGG
from Algorithm.Phase_3 import Phase_3
from Baseline.CDC import CDC
from Baseline.WRDD import WRDD
from utils.RSMA import system_update




def baseline1(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table):
    GBA(devices, edge_servers, class_proportions, args)
    SGG(edge_servers, args)
    Phase_3(args, edge_servers, devices)
    system_update(edge_servers, args)
    return

def baseline2(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table):
    GBA(devices, edge_servers, class_proportions, args)
    CDC(edge_servers, 0.5, correlation_tables, args)
    Phase_3(args, edge_servers, devices)
    system_update(edge_servers, args)
    return

def baseline3(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table):
    GBA(devices, edge_servers, class_proportions, args)
    SGG(edge_servers, args)
    WRDD(edge_servers, devices, args)
    system_update(edge_servers, args)
    return

def baseline4(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table):
    GBA(devices, edge_servers, class_proportions, args)
    CDC(edge_servers, 0.5, correlation_tables, args)
    WRDD(edge_servers, devices, args)
    system_update(edge_servers, args)
    return








