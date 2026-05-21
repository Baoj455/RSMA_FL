import pandas as pd
import os

# ==========================================
# ⚙️ 設定要轉換的 Excel 檔案路徑
# ==========================================
# 您可以改成任何您跑出來的 xlsx 檔案名稱
input_file = 'results/system_costs_cell_radius.xlsx' 

def convert_excel():
    if not os.path.exists(input_file):
        print(f"❌ 找不到檔案：{input_file}")
        return

    # 1. 讀取原本的 Excel 檔案
    print(f"📂 正在讀取 {input_file} ...")
    df = pd.read_excel(input_file)

    # ==========================================
    # 📝 轉換為 JSON 格式 (最推薦給作者的格式)
    # ==========================================
    json_file = input_file.replace('.xlsx', '.json')
    # orient='records' 會讓每一列變成一個 JSON object，indent=4 會自動排版縮排，非常易讀
    df.to_json(json_file, orient='records', indent=4)
    print(f"✅ 成功匯出 JSON 檔案：{json_file}")

    # ==========================================
    # 📄 轉換為 TXT 格式 (Tab 分隔，乾淨易讀)
    # ==========================================
    txt_file = input_file.replace('.xlsx', '.txt')
    # sep='\t' 表示使用 Tab 鍵分隔，index=False 表示不輸出最左邊的 0,1,2 數字索引
    df.to_csv(txt_file, sep='\t', index=False)
    print(f"✅ 成功匯出 TXT 檔案：{txt_file}")

if __name__ == '__main__':
    convert_excel()