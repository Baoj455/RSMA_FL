
from Baseline.CS import CS_selection
from Baseline.CDG import CDG_grouping
from Baseline.CM import CM_grouping
from Baseline.UA import UA
from Baseline.CD import CD
from Baseline.AQ import AQ
from Algorithm.Phase_3 import Phase_3  # 🌟 記得 Import Phase_3
from utils.RSMA import system_update

# ================= 1. 不剪裁不量化  =================
def baseline_A(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix=None):
    CS_selection(devices, edge_servers, args)
    CM_grouping(edge_servers, args) 
    Phase_3(args, edge_servers, devices)  
    system_update(edge_servers, args) 
    return

# ================= 2. CDG + CD  =================
def baseline_B(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix=None):
    CS_selection(devices, edge_servers, args, social_weights_matrix)
    CDG_grouping(edge_servers, args) 
    CD(edge_servers, devices, args)  
    Phase_3(args, edge_servers, devices)  
    system_update(edge_servers, args) 
    return

# ================= 3. CM + UA  =================
def baseline_C(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix=None):
    CS_selection(devices, edge_servers, args)
    CM_grouping(edge_servers, args) 
    UA(edge_servers, devices, args) 
    Phase_3(args, edge_servers, devices)  
    system_update(edge_servers, args) 
    return

# ================= 4. 純量化型  =================
def baseline_D(args, devices, edge_servers, association_map, class_proportions, correlation_tables, dropout_correlation_table, social_weights_matrix=None):
    CS_selection(devices, edge_servers, args)
    CM_grouping(edge_servers, args)
    AQ(edge_servers, devices, args)
    Phase_3(args, edge_servers, devices)  
    system_update(edge_servers, args)
    return