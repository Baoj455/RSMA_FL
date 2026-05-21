import pandas as pd
import os

main_file  = 'results/system_costs_num_edge_server.xlsx'
patch_file = 'results/patch_bw_num_edge_server.xlsx'

if not os.path.exists(main_file):
    print(f"❌ 找不到主檔案：{main_file}")
    exit()
if not os.path.exists(patch_file):
    print(f"❌ 找不到 patch 檔案：{patch_file}")
    exit()

df_main  = pd.read_excel(main_file)
df_patch = pd.read_excel(patch_file)

# patch 只有 avg_communication_cost
# 更新 avg_communication_cost，並同步調整 avg_total_cost
updated = 0
for _, row in df_patch.iterrows():
    mask = (df_main['algo'] == row['algo']) & (df_main['num_edge_server'] == row['num_edge_server'])
    if not mask.any():
        continue

    bw_old = df_main.loc[mask, 'avg_communication_cost'].values[0]
    bw_new = row['avg_communication_cost']

    df_main.loc[mask, 'avg_communication_cost'] = bw_new
    # total = bw + comp + penalty；只有 bw 變了，comp/penalty 保留舊值
    df_main.loc[mask, 'avg_total_cost'] += (bw_new - bw_old)
    updated += 1

df_main.to_excel(main_file, index=False)
print(f"✅ 合併完成！共更新 {updated} 筆 (avg_communication_cost + avg_total_cost)")
print(f"立刻執行 `python plot.py --metric num_edge_server` 重新繪圖！")
