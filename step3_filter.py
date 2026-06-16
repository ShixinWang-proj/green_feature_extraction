import os
import glob
import numpy as np
import pandas as pd


# ==========================================
# 1. 核心滤波算法：纯 Numpy 频域带通滤波 (完美绕过 scipy)
# ==========================================
def extract_clean_pulse_fft(signal, fs=100.0, lowcut=0.5, highcut=8.0):
    """使用 FFT 在频域直接截取目标频段，天生零相移，无需 scipy"""
    signal = np.asarray(signal)

    # 去除整体均值，防止零频（直流）分量过大干扰
    signal = signal - np.mean(signal)
    n = len(signal)

    # 1. 进行快速傅里叶变换，将信号转入频域
    fft_vals = np.fft.fft(signal)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)

    # 2. 构建频域掩码 (保留 0.5Hz 到 8.0Hz 之间的频率，剔除其余)
    # np.abs 确保正负频率对称处理
    mask = (np.abs(freqs) >= lowcut) & (np.abs(freqs) <= highcut)

    # 3. 将不需要的频段能量清零
    fft_vals_filtered = fft_vals * mask

    # 4. 逆傅里叶变换，回到时域
    clean_pulse = np.fft.ifft(fft_vals_filtered).real

    return clean_pulse


# ==========================================
# 2. 读取目录与第一遍扫描 (时间排序)
# ==========================================
base_path = r'D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results'
search_pattern = os.path.join(base_path, '*_parsed.csv')
csv_files = glob.glob(search_pattern)

if not csv_files:
    print(f"⚠️ 在 {base_path} 目录下没有找到任何 CSV 文件！")
else:
    print(f"🔎 开始扫描文件时间戳，共 {len(csv_files)} 个文件...\n")
    file_time_summary = []

    for file_path in csv_files:
        file_name = os.path.basename(file_path)
        try:
            df_time = pd.read_csv(file_path, usecols=['Date', 'Time'])
            datetime_str = df_time['Date'].astype(str) + ' ' + df_time['Time'].astype(str)
            datetime_series = pd.to_datetime(datetime_str, dayfirst=True, errors='coerce').dropna()

            if datetime_series.empty:
                continue

            start_time = datetime_series.min()
            end_time = datetime_series.max()
            file_time_summary.append({
                'original_path': file_path,
                'file_name': file_name,
                'start_time': start_time,
                'end_time': end_time
            })
        except Exception as e:
            print(f"❌ 扫描 {file_name} 时发生错误: {e}")

    # ==========================================
    # 3. 按时间顺序进行纯 Numpy 数据滤波处理与保存
    # ==========================================
    if file_time_summary:
        print("=" * 65)
        print("🚀 开始使用 Numpy FFT 滤波提取特征并保存 (绕过安全策略)...")
        print("=" * 65)

        file_time_summary.sort(key=lambda x: (x['start_time'], x['end_time']))

        for index, item in enumerate(file_time_summary):
            old_path = item['original_path']
            old_name = item['file_name']
            start_str = item['start_time'].strftime('%Y-%m-%d %H:%M:%S')

            print(f"🔄 [{index + 1}/{len(file_time_summary)}] 正在处理: {start_str} 的数据...")

            try:
                df = pd.read_csv(old_path)
                target_col = 'green1'

                if target_col in df.columns:
                    # 1. 提取与翻转
                    y1_raw = -df[target_col].astype(float).values

                    # 2. 标准化
                    y1_mean = np.nanmean(y1_raw)
                    y1_std = np.nanstd(y1_raw)
                    y1_std = y1_std if (not np.isnan(y1_std) and y1_std != 0) else 1.0
                    y1_normalized = (y1_raw - y1_mean) / (y1_std + 1e-8)

                    # 3. 调用极简无敌的 FFT 滤波！
                    fft_signal = extract_clean_pulse_fft(y1_normalized)

                    # 4. 作为新列 butter_green1 (保持名字不变兼容后续代码) 加入
                    df['butter_green1'] = np.round(fft_signal, 5)
                else:
                    print(f"   ⚠️ 警告: {old_name} 中未找到 {target_col} 列。")

                time_prefix = item['start_time'].strftime('%Y%m%d_%H%M%S')
                new_name = old_name if (old_name.startswith('202') and len(
                    old_name.split('_')[0]) == 8) else f"{time_prefix}_{old_name}"
                new_path = os.path.join(base_path, new_name)

                df.to_csv(new_path, index=False, encoding='utf-8')
                if new_path != old_path and os.path.exists(old_path):
                    os.remove(old_path)

                print(f"   ✅ 完成！已保存至: {new_name}")

            except Exception as e:
                print(f"   ❌ 处理并保存 {old_name} 时发生错误: {e}")

        print("\n🎉 全部处理完毕！已利用 Numpy FFT 完成滤波特征提取。")