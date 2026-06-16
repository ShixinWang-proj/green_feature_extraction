import pickle
import numpy as np
import pandas as pd


df = pd.read_csv(r"D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results\ppg_extracted_features.csv")
threshold = 1e6
filtered_df = df[(df['前面积'] <= threshold) & (df['后面积'] <= threshold)].copy()

# 1. 加载目标分布缓存
fp = r"D:\Workspace\5_Data\hex_decode\2025\_target_dist_cache.pkl"
with open(fp, "rb") as f:
    target_dist_cache = pickle.load(f)

print("🎉 特征分布缓存加载成功！")


# 2. 定义基于 1D Wasserstein 距离的分布迁移函数 (无需 SciPy 版本)
def wasserstein_1d_mapping(source_arr, target_arr):
    """
    利用 1D 最优传输最小化 Wasserstein 距离。
    纯 numpy + pandas 实现，避开 scipy 的 DLL 拦截问题。
    """
    source_arr = np.asarray(source_arr, dtype=np.float64)
    target_arr = np.asarray(target_arr, dtype=np.float64)

    target_clean = target_arr[~np.isnan(target_arr)]
    if len(target_clean) == 0:
        return source_arr

    # 对目标分布排序，并生成对应的均匀分位数 [0, 1]
    target_sorted = np.sort(target_clean)
    target_quantiles = np.linspace(0, 1, len(target_sorted))

    # 🌟 核心替换：使用 Pandas 替代 SciPy 进行排名
    # pd.Series.rank() 默认的 method 就是 'average'，完美处理连续相同值
    source_ranks = pd.Series(source_arr).rank(method='average').values

    # 将排名归一化到 [0, 1] 区间
    source_quantiles = (source_ranks - 1) / (len(source_arr) - 1)

    # 通过线性插值，将源分位数映射到目标分布的真实值域上
    mapped_arr = np.interp(source_quantiles, target_quantiles, target_sorted)

    return mapped_arr


# 3. 执行 Domain Adaptation
print("\n⏳ 正在利用 Wasserstein 距离 (最优传输) 进行域适应转换...")

filtered_df['前面积_DA'] = wasserstein_1d_mapping(
    filtered_df['前面积'].values,
    target_dist_cache['area_up']
)

filtered_df['后面积_DA'] = wasserstein_1d_mapping(
    filtered_df['后面积'].values,
    target_dist_cache['area_down']
)

print("✅ 域适应完成！已生成新列 '前面积_DA' 和 '后面积_DA'。")

# 4. 打印统计信息，验证 DA 效果
print("\n📊 分布迁移效果对比:")
print("-" * 60)
print(f"🔹 【前面积】原均值: {filtered_df['前面积'].mean():.4f} -> DA 后均值: {filtered_df['前面积_DA'].mean():.4f}")
print(f"🔹 【前面积】原标准差: {filtered_df['前面积'].std():.4f} -> DA 后标准差: {filtered_df['前面积_DA'].std():.4f}")
print("-" * 60)
print(f"🔹 【后面积】原均值: {filtered_df['后面积'].mean():.4f} -> DA 后均值: {filtered_df['后面积_DA'].mean():.4f}")
print(f"🔹 【后面积】原标准差: {filtered_df['后面积'].std():.4f} -> DA 后标准差: {filtered_df['后面积_DA'].std():.4f}")
print("-" * 60)

import os

# 5. 保存带有域适应特征的数据
# 您可以根据需要修改输出路径和文件名
output_filename = "ppg_extracted_features_adapted.csv"

# 假设您的数据都在同一个目录下，这里提取原文件的目录路径
output_dir = r"D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results"
output_path = os.path.join(output_dir, output_filename)

# 如果您希望输出的表格更加整洁，可以选择只保留转换后的面积，覆盖原列（可选）：
# filtered_df['前面积'] = filtered_df['前面积_DA']
# filtered_df['后面积'] = filtered_df['后面积_DA']
# filtered_df = filtered_df.drop(columns=['前面积_DA', '后面积_DA'])

# 保存为 CSV 文件
filtered_df.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"💾 包含目标域分布的最终数据已成功保存至:\n -> {output_path}")