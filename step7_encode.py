import pandas as pd
import os


def encode_dataframe_to_hex(df, output_file='output.txt'):
    """
    将DataFrame中的数据编码为指定的16进制格式并保存到TXT文件中。
    """
    # 确保 timestamp 列是 datetime 对象，并安全处理时区
    # 如果本身没有时区信息，则赋予上海时区；如果已有，则无需重复 localize
    if df['timestamp'].dt.tz is None:
        df['timestamp'] = df['timestamp'].dt.tz_localize('Asia/Shanghai')

    # 1. 后四列全转为整数 (处理可能存在的NaN为0，确保转换成功)
    # 并且使用 clip(lower=0) 确保没有负数，防止16进制转换出现带减号的乱码
    cols = ['rri_ms', 'asc_area', 'desc_area', 'motion']
    df[cols] = df[cols].fillna(0).clip(lower=0).astype(int)

    blocks = []
    last_timestamp = None
    current_block = ""

    # 2. 逐行处理
    for _, row in df.iterrows():
        # 获取Unix时间戳并转为整数（秒级）
        ts_unix = int(row['timestamp'].timestamp())

        # 将各特征转为指定位数的16进制字符串 (使用大写X, 补零)
        # rri_ms: 3位, asc_area: 5位, desc_area: 5位, motion: 4位
        rri_hex = f"{row['rri_ms']:03X}"
        asc_hex = f"{row['asc_area']:05X}"
        desc_hex = f"{row['desc_area']:05X}"
        motion_hex = f"{row['motion']:04X}"

        data_str = rri_hex + asc_hex + desc_hex + motion_hex

        # 判断时间戳是否改变
        if ts_unix != last_timestamp:
            # 如果不是第一行，先保存上一个时间戳的数据块
            if current_block:
                blocks.append(current_block)

            # 时间戳转为8位16进制
            ts_hex = f"{ts_unix:08X}"

            # 开启新块：时间戳 + 特征数据
            current_block = ts_hex + data_str
            last_timestamp = ts_unix
        else:
            # 时间戳没变，直接把特征数据接在后面
            current_block += data_str

    # 将最后一块追加进去
    if current_block:
        blocks.append(current_block)

    # 时间戳不同的块之间用空格连接
    final_output = " ".join(blocks)

    # 3. 将全部内容保存在txt文件里
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_output)

    print(f"✅ 数据已成功转换并保存至: {output_file}")
    return final_output


# ==========================================
# 🚀 执 行 逻辑
# ==========================================
# ==========================================
# 🚀 执 行 逻辑 (已修复列名重复 Bug)
# ==========================================
if __name__ == '__main__':
    # 1. 读取我们上一步生成的域适应后的特征数据
    input_csv = r"D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results\ppg_extracted_features_adapted.csv"
    output_txt = r"D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results\hex_encoded_features.txt"

    print(f"⏳ 正在加载数据: {input_csv}")
    df = pd.read_csv(input_csv)

    # 2. 列名映射与清洗
    # 优先检查是否存在域适应后的列
    if '前面积_DA' in df.columns:
        # 如果存在，丢弃原始未转换的面积列，避免重命名时发生冲突
        df = df.drop(columns=['前面积', '后面积'], errors='ignore')

        rename_dict = {
            '时间戳': 'timestamp',
            'rri': 'rri_ms',
            '前面积_DA': 'asc_area',
            '后面积_DA': 'desc_area',
            '体动': 'motion'
        }
        print("🔍 检测到域适应(DA)特征，将使用 DA 后的面积数据进行编码。")
    else:
        # 如果没有DA列，则正常使用原列
        rename_dict = {
            '时间戳': 'timestamp',
            'rri': 'rri_ms',
            '前面积': 'asc_area',
            '后面积': 'desc_area',
            '体动': 'motion'
        }
        print("🔍 未检测到域适应(DA)特征，将使用原始面积数据进行编码。")

    # 执行严格的 1对1 重命名
    df = df.rename(columns=rename_dict)

    # 确保时间列为正确的 datetime 格式
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 3. 开始 16 进制打包转换
    print("⏳ 正在进行 16 进制协议编码压缩...")
    encode_dataframe_to_hex(df, output_txt)
