import numpy as np
import pandas as pd
import math
import os
import glob
from tqdm import tqdm

# ==========================================
# 1. 数据加载与预处理
# ==========================================
base_path = r'D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results'
search_pattern = os.path.join(base_path, '202*.csv')
file_list = sorted(glob.glob(search_pattern))

if file_list:
    df_list = [pd.read_csv(f) for f in file_list]
    df = pd.concat(df_list, ignore_index=True)
    print(f"✅ 数据加载就绪，总行数: {len(df)}")
else:
    print("❌ 未找到数据文件，请检查路径！")
    exit()

# 清理多余列并处理缺失值
columns_to_drop = ['clean_green1', 'butter_green1']
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
df['green1'] = df['green1'].ffill().fillna(0)  # 简单填补缺失值

# 根据原代码逻辑，反转信号极性
INVERT_POLARITY = True
polarity_multiplier = -1.0 if INVERT_POLARITY else 1.0
raw_y = df['green1'].values * polarity_multiplier

# ==========================================
# 2. One-pass 算法参数与矩阵预计算
# ==========================================
fs = 100  # 采样率 100Hz
window_sec = 10.0  # 分块处理窗口（10秒）
chunk_size = int(fs * window_sec)

# 频域范围设定：10秒窗口基频是 0.1Hz。
# 为了保留最高 5Hz (300 BPM) 的生理特征，我们需要 k=50 个谐波。
# q = 1 (直流常数项) + 50 * 2 (正弦和余弦) = 101
q = 201
rho = 0  # 粗糙度惩罚系数 (相当于低通滤波的截止锐度)

print(f"⚙️ 构建正交基矩阵与惩罚矩阵 (q={q}, 窗口={window_sec}s)...")

# 预先构建标准窗口的 Phi 矩阵和 W 矩阵
t_chunk = np.linspace(0, window_sec, chunk_size, endpoint=False)
Phi = np.zeros((chunk_size, q))
Phi[:, 0] = 1 / np.sqrt(window_sec)

W = np.zeros((q, q))
for k in range(1, (q + 1) // 2):
    freq = k / window_sec
    # 填充傅里叶基
    Phi[:, 2 * k - 1] = np.sqrt(2 / window_sec) * np.cos(2 * np.pi * freq * t_chunk)
    Phi[:, 2 * k] = np.sqrt(2 / window_sec) * np.sin(2 * np.pi * freq * t_chunk)
    # 计算二阶导数能量作为惩罚权重
    penalty = (2 * np.pi * freq) ** 4
    W[2 * k - 1, 2 * k - 1] = penalty
    W[2 * k, 2 * k] = penalty

# H_hat 在均匀采样下近似为单位阵 (论文创新点)
H_hat = np.eye(q)

# 终极加速：预先求逆！因为矩阵尺寸极小 (101x101)，逆矩阵可以瞬间算好并复用
inv_mat = np.linalg.inv(H_hat + rho * W)

# ==========================================
# 3. 核心流式处理管线 (Chunked Vectorized)
# ==========================================
ac_signal = np.zeros_like(raw_y)
num_chunks = math.ceil(len(raw_y) / chunk_size)

print("🚀 开始执行单遍流式信号重构...")

for i in tqdm(range(num_chunks), desc="Processing Chunks", unit="blk"):
    start_idx = i * chunk_size
    end_idx = min(start_idx + chunk_size, len(raw_y))
    current_len = end_idx - start_idx

    chunk_raw = raw_y[start_idx:end_idx]

    # 扣除局部基线 (避免边界突变引起的吉布斯振铃效应)
    chunk_mean = np.mean(chunk_raw)
    chunk_ac = chunk_raw - chunk_mean

    if current_len == chunk_size:
        # 1. 空间压缩投影：用内积算出 G 向量 (完美等价于逐点累加)
        G = Phi.T @ chunk_ac

        # 2. 求解当前块的系数 a_hat
        a_hat = inv_mat @ (G / chunk_size)

        # 3. 重构平滑波形
        reconstructed = Phi @ a_hat
        ac_signal[start_idx:end_idx] = reconstructed

    else:
        # 处理尾部不足一个窗口的剩余数据：动态生成临时矩阵
        t_temp = t_chunk[:current_len]
        Phi_temp = np.zeros((current_len, q))
        Phi_temp[:, 0] = 1 / np.sqrt(window_sec)
        for k in range(1, (q + 1) // 2):
            freq = k / window_sec
            Phi_temp[:, 2 * k - 1] = np.sqrt(2 / window_sec) * np.cos(2 * np.pi * freq * t_temp)
            Phi_temp[:, 2 * k] = np.sqrt(2 / window_sec) * np.sin(2 * np.pi * freq * t_temp)

        G_temp = Phi_temp.T @ chunk_ac
        a_hat_temp = inv_mat @ (G_temp / current_len)
        ac_signal[start_idx:end_idx] = Phi_temp @ a_hat_temp

print("✅ 处理完成！")

# ==========================================
# 4. 结果保存
# ==========================================
out_npy_path = os.path.join(base_path, 'ac_signal_onepass.npy')
np.save(out_npy_path, ac_signal)
print(f"💾 滤波后的交流波形数据已保存至: {out_npy_path}")

