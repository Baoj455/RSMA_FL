from Algorithm.Phase_1 import Phase_1
from Algorithm.Phase_2 import Phase_2
from Algorithm.Phase_3 import Phase_3
from Algorithm.Phase_4 import Phase_4

def MDSGD(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix):
    Phase_1(args, devices, edge_servers, association_map, class_proportions, correlation_tables, social_weights_matrix)
    Phase_2(args, edge_servers, association_map, correlation_tables, dropout_correlation_table, social_weights_matrix)
    Phase_3(args, edge_servers, devices)
    Phase_4(devices, edge_servers, class_proportions, correlation_tables, args)
    return