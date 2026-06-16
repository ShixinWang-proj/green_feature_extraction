import numpy as np
import pandas as pd
import math
import os
import glob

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

# 1. 删除不需要的列
columns_to_drop = ['clean_green1', 'butter_green1']
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
print(f"✅ 已清理多余列，当前列名: {df.columns.tolist()}")

# 2. 中值滤波辅助函数
def c_style_median_of_3(a, b, c):
    if a > b:
        if b > c: return b
        elif a > c: return c
        else: return a
    else:
        if a > c: return a
        elif b > c: return c
        else: return b

# 3. 核心流式处理管线
def process_ppg_pipeline_commercial(df, target_col='green1', sampling_rate_hz=100):
    INVERT_POLARITY = True
    MAX_SLEW_RATE = 50000.0
    DC_ALPHA = 0.95
    MIN_AC_AMP = 500.0
    MIN_VALID_AMP = 15.0
    EMA_ALPHA = 0.3
    REFRACTORY_PTS = int(250.0 / (1000.0 / sampling_rate_hz))

    time_per_point_ms = 1000.0 / sampling_rate_hz
    polarity_multiplier = -1.0 if INVERT_POLARITY else 1.0

    prev_clean_y = None
    ring_buf = [0.0, 0.0, 0.0]
    buf_idx = 0
    buf_filled = False
    prev_raw_dc = None
    prev_ac_y = 0.0
    prev_smooth_ac = None
    last_feature_idx = 0

    PHASE_WAITING_FOR_VALLEY = 0
    PHASE_WAITING_FOR_PEAK = 1
    current_phase = PHASE_WAITING_FOR_VALLEY

    upper_th = 5000.0
    lower_th = -5000.0
    local_max = float('-inf')
    local_max_x = 0
    local_min = float('inf')
    local_min_x = 0
    v1_x = 0
    v1_y = 0.0
    precise_v1_x = 0.0

    run_sum = run_enmo = snap_area = snap_enmo = area_up_saved = 0.0
    run_pts = snap_pts = 0
    baseline_rri = display_hr_state = baseline_1g = 0.0

    extracted_features = []
    ac_y_history = np.zeros(len(df))
    enmo_history = np.zeros(len(df))

    for i, row in enumerate(df.itertuples()):
        raw_val = getattr(row, target_col)
        if pd.isna(raw_val): continue
        raw_y = float(raw_val) * polarity_multiplier

        try:
            acc_x, acc_y, acc_z = float(row.accX), float(row.accY), float(row.accZ)
        except AttributeError:
            acc_x, acc_y, acc_z = 0.0, 0.0, 0.0

        if math.isnan(acc_x) or math.isnan(acc_y) or math.isnan(acc_z):
            acc_norm = baseline_1g if baseline_1g != 0.0 else 2000.0
        else:
            acc_norm = math.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2)

        if baseline_1g == 0.0: baseline_1g = acc_norm
        enmo = abs(acc_norm - baseline_1g)
        if enmo < 300.0: baseline_1g = baseline_1g * 0.99 + acc_norm * 0.01

        if prev_clean_y is None: clamped_y = raw_y
        else:
            diff = raw_y - prev_clean_y
            if diff > MAX_SLEW_RATE: clamped_y = prev_clean_y + MAX_SLEW_RATE
            elif diff < -MAX_SLEW_RATE: clamped_y = prev_clean_y - MAX_SLEW_RATE
            else: clamped_y = raw_y
        prev_clean_y = clamped_y

        ring_buf[buf_idx] = clamped_y
        buf_idx = (buf_idx + 1) % 3
        buf_filled = buf_filled or (buf_idx == 0)
        final_raw_y = c_style_median_of_3(ring_buf[0], ring_buf[1], ring_buf[2]) if buf_filled else clamped_y

        if prev_raw_dc is None:
            prev_raw_dc = final_raw_y
            ac_y = 0.0
        else:
            ac_y = final_raw_y - prev_raw_dc + DC_ALPHA * prev_ac_y
        prev_raw_dc = final_raw_y
        prev_ac_y = ac_y

        if prev_smooth_ac is None: smooth_ac = ac_y
        else: smooth_ac = prev_smooth_ac * (1.0 - EMA_ALPHA) + ac_y * EMA_ALPHA
        prev_smooth_ac = smooth_ac

        ac_y_history[i] = smooth_ac
        enmo_history[i] = enmo

        upper_th -= (upper_th / 128.0)
        lower_th -= (lower_th / 128.0)
        if upper_th < MIN_AC_AMP: upper_th = MIN_AC_AMP
        if lower_th > -MIN_AC_AMP: lower_th = -MIN_AC_AMP
        if smooth_ac > upper_th: upper_th = smooth_ac
        if smooth_ac < lower_th: lower_th = smooth_ac

        if current_phase == PHASE_WAITING_FOR_VALLEY:
            run_sum += smooth_ac
            run_enmo += enmo
            run_pts += 1

            if smooth_ac < local_min:
                local_min = smooth_ac
                local_min_x = i
                snap_area = run_sum
                snap_enmo = run_enmo
                snap_pts = run_pts

            rebound_amp = smooth_ac - local_min
            current_wave_drop = (local_max - local_min) if local_max != float('-inf') else (MIN_VALID_AMP * 2)
            dynamic_rebound_th = max(current_wave_drop * 0.15, MIN_VALID_AMP)

            if rebound_amp > dynamic_rebound_th and (i - last_feature_idx) > REFRACTORY_PTS:
                v2_x = local_min_x
                v2_y = local_min
                last_feature_idx = v2_x

                if precise_v1_x > 0.0:
                    if v2_x > v1_x > 0:
                        search_window = ac_y_history[v1_x: v2_x]
                        if len(search_window) > 0:
                            true_peak_idx = v1_x + int(np.argmax(search_window))
                            true_peak_val = search_window[int(np.argmax(search_window))]
                        else:
                            true_peak_idx = local_max_x
                            true_peak_val = local_max
                    else:
                        true_peak_idx = local_max_x
                        true_peak_val = local_max

                    if true_peak_idx > v1_x > 0:
                        v1_to_peak_window = ac_y_history[v1_x: true_peak_idx]
                        if len(v1_to_peak_window) > 0:
                            real_min_relative_idx = int(np.argmin(v1_to_peak_window))
                            real_min_val = v1_to_peak_window[real_min_relative_idx]

                            if real_min_val < v1_y:
                                is_correction_valid = True
                                added_time_ms = real_min_relative_idx * time_per_point_ms

                                if baseline_rri > 0 and len(extracted_features) > 0:
                                    last_rri = extracted_features[-1]['rri_raw']
                                    if (last_rri + added_time_ms) > (baseline_rri * 1.5):
                                        is_correction_valid = False

                                if is_correction_valid:
                                    v1_x = v1_x + real_min_relative_idx
                                    v1_y = real_min_val
                                    precise_v1_x = float(v1_x)

                                    if len(extracted_features) > 0:
                                        extracted_features[-1]['valley_idx'] = int(v1_x)
                                        extracted_features[-1]['area_down'] = 0
                                        extracted_features[-1]['rri_raw'] = round(last_rri + added_time_ms, 2)
                                        if extracted_features[-1]['rri_raw'] > 0:
                                            extracted_features[-1]['hr_raw'] = round(60000.0 / extracted_features[-1]['rri_raw'], 1)

                    rri_ms = (v2_x - v1_x) * time_per_point_ms
                    min_peak_to_valley_pts = int(100.0 / time_per_point_ms)
                    is_morphology_valid = True

                    if (v2_x - true_peak_idx) < min_peak_to_valley_pts: is_morphology_valid = False
                    if (true_peak_idx - v1_x) < int(50.0 / time_per_point_ms): is_morphology_valid = False

                    area_down = snap_area - (snap_pts * v2_y)
                    total_pts = snap_pts + run_pts

                    if 300 <= rri_ms <= 2500 and area_down > 0 and is_morphology_valid:
                        if baseline_rri == 0.0:
                            baseline_rri = rri_ms
                            display_hr_state = 60000.0 / rri_ms

                        is_valid_beat = True
                        if rri_ms > baseline_rri * 1.8 or rri_ms < baseline_rri * 0.45 or rri_ms > 2000.0:
                            is_valid_beat = False

                        if is_valid_beat:
                            raw_hr = 60000.0 / rri_ms
                            baseline_rri = baseline_rri * 0.75 + rri_ms * 0.25
                            display_hr_state = display_hr_state * 0.85 + raw_hr * 0.15
                            motion_mean = (snap_enmo + run_enmo) / (total_pts if total_pts > 0 else 1)

                            amp_up = true_peak_val - v1_y
                            amp_down = true_peak_val - v2_y
                            raw_area_up = max(0.0, area_up_saved if amp_up > MIN_VALID_AMP else 0.0)
                            raw_area_down = max(0.0, area_down if amp_down > MIN_VALID_AMP else 0.0)

                            record_date = getattr(row, 'Date', '')
                            record_time = getattr(row, 'Time', '')
                            record_datetime = f"{record_date} {record_time}".strip()

                            extracted_features.append({
                                'datetime': record_datetime if record_datetime else f"Point_{i}",
                                'rri_raw': round(rri_ms, 2),
                                'hr_raw': round(raw_hr, 1),
                                'hr_display': int(display_hr_state),
                                'area_up': int(raw_area_up),
                                'area_down': int(raw_area_down),
                                'motion': int(motion_mean) if not math.isnan(motion_mean) else 0,
                                'peak_idx': int(true_peak_idx),
                                'valley_idx': int(v2_x),
                                'is_recovered': 0
                            })

                v1_x = v2_x
                precise_v1_x = float(v1_x)
                v1_y = v2_y
                local_max = float('-inf')

                over_run_sum = run_sum - snap_area
                over_run_pts = run_pts - snap_pts
                carried_area = over_run_sum - (over_run_pts * v1_y)
                run_sum = carried_area if carried_area > 0 else 0.0
                run_enmo = run_enmo - snap_enmo
                run_pts = over_run_pts
                current_phase = PHASE_WAITING_FOR_PEAK

        elif current_phase == PHASE_WAITING_FOR_PEAK:
            if smooth_ac < v1_y:
                is_correction_valid = True
                added_time_ms = (i - v1_x) * time_per_point_ms

                if baseline_rri > 0 and len(extracted_features) > 0:
                    last_rri = extracted_features[-1]['rri_raw']
                    if (last_rri + added_time_ms) > (baseline_rri * 1.5):
                        is_correction_valid = False

                if is_correction_valid:
                    v1_y = smooth_ac
                    v1_x = i
                    precise_v1_x = float(i)
                    last_feature_idx = i

                    if len(extracted_features) > 0:
                        extracted_features[-1]['valley_idx'] = int(v1_x)
                        extracted_features[-1]['rri_raw'] = round(last_rri + added_time_ms, 2)
                        if extracted_features[-1]['rri_raw'] > 0:
                            extracted_features[-1]['hr_raw'] = round(60000.0 / extracted_features[-1]['rri_raw'], 1)

            current_height = smooth_ac - v1_y
            if current_height > 0: run_sum += current_height
            run_enmo += enmo
            run_pts += 1

            if smooth_ac > local_max:
                local_max = smooth_ac
                local_max_x = i
                snap_area = run_sum
                snap_enmo = run_enmo
                snap_pts = run_pts

            drop_amp = local_max - smooth_ac
            current_wave_rise = local_max - v1_y
            dynamic_drop_th = max(current_wave_rise * 0.15, MIN_VALID_AMP)

            if drop_amp > dynamic_drop_th and (i - last_feature_idx) > REFRACTORY_PTS:
                area_up_saved = snap_area
                local_min = float('inf')
                last_feature_idx = local_max_x

                over_run_sum = run_sum - snap_area
                over_run_pts = run_pts - snap_pts
                run_sum = over_run_sum + (over_run_pts * v1_y)
                run_enmo = run_enmo - snap_enmo
                run_pts = over_run_pts
                current_phase = PHASE_WAITING_FOR_VALLEY

        # ================= 回溯机制 =================
        timeout_pts = (baseline_rri * 1.5) / time_per_point_ms if baseline_rri > 0 else (1500.0 / time_per_point_ms)

        if current_phase == PHASE_WAITING_FOR_VALLEY and v1_x > 0 and (i - v1_x) > timeout_pts:
            search_start = int(v1_x + (baseline_rri * 0.4) / time_per_point_ms) if baseline_rri > 0 else int(v1_x + 30)
            search_end = i

            if search_end > search_start > 0:
                avg_enmo = np.mean(enmo_history[search_start:search_end])
                if avg_enmo < 1200.0:
                    search_window = ac_y_history[search_start:search_end]
                    if len(search_window) > 0:
                        local_max_sb = np.max(search_window)
                        local_max_sb_idx = search_start + int(np.argmax(search_window))
                        backup_th = max(MIN_AC_AMP, upper_th * 0.3)

                        if local_max_sb > backup_th:
                            valley_search_window = ac_y_history[local_max_sb_idx:search_end]
                            if len(valley_search_window) > 0:
                                local_min_sb = np.min(valley_search_window)
                                local_min_sb_idx = local_max_sb_idx + int(np.argmin(valley_search_window))

                                rri_ms = (local_min_sb_idx - v1_x) * time_per_point_ms
                                if 300 <= rri_ms <= 2500:
                                    raw_hr = 60000.0 / rri_ms
                                    baseline_rri = baseline_rri * 0.75 + rri_ms * 0.25
                                    display_hr_state = display_hr_state * 0.85 + raw_hr * 0.15

                                    record_date = getattr(row, 'Date', '')
                                    record_time = getattr(row, 'Time', '')
                                    record_datetime = f"{record_date} {record_time}".strip()

                                    extracted_features.append({
                                        'datetime': record_datetime if record_datetime else f"Point_{i}",
                                        'rri_raw': round(rri_ms, 2),
                                        'hr_raw': round(raw_hr, 1),
                                        'hr_display': int(display_hr_state),
                                        'area_up': 0,
                                        'area_down': 0,
                                        'motion': int(avg_enmo),
                                        'peak_idx': int(local_max_sb_idx),
                                        'valley_idx': int(local_min_sb_idx),
                                        'is_recovered': 1
                                    })

                                    v1_x = local_min_sb_idx
                                    v1_y = local_min_sb
                                    precise_v1_x = float(v1_x)
                                    last_feature_idx = v1_x
                                    upper_th = max(local_max_sb * 1.2, MIN_AC_AMP)
                                    lower_th = min(local_min_sb * 1.2, -MIN_AC_AMP)

                                    current_phase = PHASE_WAITING_FOR_PEAK
                                    local_max = float('-inf')
                                    run_sum = run_enmo = 0.0
                                    run_pts = 0
                else:
                    upper_th *= 0.5
                    lower_th *= 0.5
                    v1_x = i - int(baseline_rri / time_per_point_ms) if baseline_rri > 0 else i - 50
                    precise_v1_x = float(v1_x)

    return pd.DataFrame(extracted_features), ac_y_history

# 4. 执行管线
features_df, ac_signal = process_ppg_pipeline_commercial(df, target_col='green1', sampling_rate_hz=100)
print(f"✅ 处理完成，共提取到 {len(features_df)} 个心搏特征！")
print(f"🔍 其中包含 {features_df['is_recovered'].sum() if 'is_recovered' in features_df.columns else 0} 个由回溯机制挽救的心跳。")

# 5. 特征提取与格式化输出 (修复日期解析)
if not features_df.empty:
    try:
        # 强制指定 日-月-年 时:分:秒 格式
        features_df['datetime'] = pd.to_datetime(
            features_df['datetime'], format='%d-%m-%Y %H:%M:%S'
        ).dt.strftime('%Y-%m-%d %H:%M:%S')
    except Exception as e:
        print(f"⚠️ 严格模式转换失败，尝试容错模式: {e}")
        features_df['datetime'] = pd.to_datetime(
            features_df['datetime'], dayfirst=True, errors='coerce'
        ).dt.strftime('%Y-%m-%d %H:%M:%S')

    features_df['area_up'] = features_df['area_up'].clip(lower=0)
    features_df['area_down'] = features_df['area_down'].clip(lower=0)
    valid_rri_mask = (features_df['rri_raw'] >= 300) & (features_df['rri_raw'] <= 2500)
    final_features_df = features_df.loc[valid_rri_mask, ['datetime', 'rri_raw', 'area_up', 'area_down', 'motion']].copy()
    final_features_df.columns = ['时间戳', 'rri', '前面积', '后面积', '体动']

    output_path = os.path.join(base_path, 'ppg_extracted_features.csv')
    final_features_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"💾 最终特征表已成功导出: {output_path}")
else:
    print("⚠️ 警告：没有提取到任何有效特征！")

np.save(os.path.join(base_path, 'ac_signal.npy'), ac_signal)
print("💾 交流波形数据也已保存为 npy 文件！")