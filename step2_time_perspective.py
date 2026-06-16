import os
import glob
import pandas as pd

# 1. 设定读取目录
base_path = r'D:\Workspace\5_Data\bupt_ring_selftest\wsx\报告\green\parsed_results'
search_pattern = os.path.join(base_path, '*_parsed.csv')
csv_files = glob.glob(search_pattern)

if not csv_files:
    print(f"⚠️ 在 {base_path} 目录下没有找到任何 CSV 文件！")
else:
    print(f"🔎 开始分析时间跨度，共找到 {len(csv_files)} 个文件...\n")
    print("-" * 50)

    file_time_summary = []

    for file_path in csv_files:
        file_name = os.path.basename(file_path)

        try:
            # 读取数据
            df = pd.read_csv(file_path)

            if df.empty or 'Date' not in df.columns or 'Time' not in df.columns:
                print(f"⚠️ {file_name}: 数据为空或缺少时间列，跳过。")
                continue

            # 2. 拼接 Date 和 Time，转换为 datetime 对象
            datetime_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
            df['Datetime'] = pd.to_datetime(datetime_str, dayfirst=True, errors='coerce')
            df = df.dropna(subset=['Datetime'])

            if df.empty:
                continue

            # 3. 提取开始时间、结束时间
            start_time = df['Datetime'].min()
            end_time = df['Datetime'].max()

            # 4. 计算时长与缺失占比
            absolute_span = end_time - start_time
            unique_seconds = df['Datetime'].nunique()
            expected_seconds = int(absolute_span.total_seconds()) + 1
            missing_seconds = expected_seconds - unique_seconds
            missing_ratio = (missing_seconds / expected_seconds) * 100 if expected_seconds > 0 else 0.0

            # 将原始路径也存下来，方便后面重命名
            file_time_summary.append({
                'original_path': file_path,
                'file_name': file_name,
                'start_time': start_time,
                'end_time': end_time,
                'missing_seconds': missing_seconds,
                'missing_ratio': missing_ratio
            })

            # 打印单个文件详情...
            # (为了代码简洁，这里省略了逐个打印的 print 语句，保留核心逻辑)

        except Exception as e:
            print(f"❌ 处理 {file_name} 时发生错误: {e}")

    # 5. 排序与重命名逻辑
    if file_time_summary:
        print("\n" + "=" * 60)
        print("🚀 开始按照时间顺序重命名文件...")
        print("=" * 60)

        # 严格按开始时间升序排列
        file_time_summary.sort(key=lambda x: (x['start_time'], x['end_time']))

        for index, item in enumerate(file_time_summary):
            old_path = item['original_path']
            old_name = item['file_name']

            # 提取格式化的时间前缀，例如: 20260611_113138
            time_prefix = item['start_time'].strftime('%Y%m%d_%H%M%S')

            # 检查文件是否已经被重命名过（避免多次运行代码导致前缀套娃）
            if old_name.startswith('202') and len(old_name.split('_')[0]) == 8:
                print(f"⏭️ 已带有时间前缀，跳过重命名: {old_name}")
                continue

            # 拼接新文件名：YYYYMMDD_HHMMSS_原文件名
            new_name = f"{time_prefix}_{old_name}"
            new_path = os.path.join(base_path, new_name)

            # 执行重命名
            os.rename(old_path, new_path)

            # 打印结果展示
            start_str = item['start_time'].strftime('%Y-%m-%d %H:%M:%S')
            m_ratio = item['missing_ratio']
            print(f"✅ [{index + 1}] 重命名完成:")
            print(f"   原名: {old_name}")
            print(f"   新名: {new_name} (缺失率: {m_ratio:.2f}%)")
            print("-" * 30)

        print("\n🎉 全部重命名完毕！以后读取此目录，默认即为时间先后顺序。")