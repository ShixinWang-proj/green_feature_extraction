import os
import glob
import pandas as pd

# 1. 设置路径与创建保存结果的子目录
base_path = r'D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green'
output_dir = os.path.join(base_path, 'parsed_results')  # 定义子目录名称
os.makedirs(output_dir, exist_ok=True)  # 自动创建子目录（若已存在则忽略）

# 2. 获取目录下所有的 CSV 文件
csv_files = glob.glob(os.path.join(base_path, '*.csv'))

# 3. 遍历处理每个文件
for file_path in csv_files:
    file_name = os.path.basename(file_path)
    all_rows = []

    # 用于继承上一行的日期和时间戳
    cur_date, cur_time, cur_duration = "", "", ""

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # 过滤空行和无关的结束符
            if not line or line == '}':
                continue

            # 拆分时间前缀和传感器数据部分
            if ',' in line:
                parts = line.split(',', 3)
                cur_date, cur_time, cur_duration = [p.strip() for p in parts[:3]]
                data_part = parts[3].strip() if len(parts) > 3 else ""
            else:
                data_part = line

            # 解析键值对 (如 green1:8753839)
            if data_part:
                # 初始化这一行的数据字典
                row_data = {'Date': cur_date, 'Time': cur_time, 'Duration': cur_duration}

                for kv in data_part.split(';'):
                    if ':' in kv:
                        k, v = kv.split(':', 1)
                        row_data[k.strip()] = v.strip()

                all_rows.append(row_data)

    # 4. 转换为 DataFrame 并保存到子目录
    if all_rows:
        df = pd.DataFrame(all_rows)
        # 组装输出文件的完整路径
        output_path = os.path.join(output_dir, file_name.replace('.csv', '_parsed.csv'))

        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"✅ 成功处理: {file_name} -> 包含 {len(df)} 行数据")