
"""
滑动窗口阻力衰减分析 (CHAMP 数据)
- 清洗合并后的 Parquet 文件
- 使用 1.5 小时窗口、0.5 小时步长
- 调用能量法、高斯法，可选 DSST+SG (默认关闭)
- 输出每个窗口的 Δa 和衰减速率，并绘制时间序列图
"""

import os
import time
import io
import inspect
import contextlib
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from matplotlib import rcParams

from decay_analyzer.data.params_config import (
    RunParams, SatelliteParams, OrbitPhysicsParams,
    EnergyMethodConfig, GaussVariationalConfig, DecayExtractionConfig
)
from decay_analyzer.methods.energy import run_energy_method_analysis
from decay_analyzer.methods.gauss import run_gauss_variational_analysis
# 可选 DSST 相关导入
from decay_analyzer.methods.dsst import run_dsst_average_analysis
from decay_analyzer.methods.sg_filter import run_sg_filter_analysis

# ================== 配置参数 ==================
INPUT_PARQUET = "champ_2003_oct_dec.parquet"   # 原始合并文件
CLEANED_PARQUET = "champ_2003_oct_dec_cleaned.parquet"  # 清洗后文件
OUTPUT_DIR = Path("sliding_window_results")
OUTPUT_DIR.mkdir(exist_ok=True)

WINDOW_HOURS = 1.5          # 窗口长度 (小时)
STEP_HOURS = 1.5            # 滑动步长 (小时)
MIN_POINTS = 10             # 窗口内最少点数要求
USE_DSST = True             # 是否使用 DSST 方法 (耗时较大，默认关闭)
QUIET_METHOD_OUTPUT = True  # 静默 energy/gauss/dsst 内部打印
PROGRESS_MIN_INTERVAL = 5 # 进度条刷新间隔（秒），减小终端跳动

# Savitzky-Golay 参数：窗口长度 和 多项式阶数
# - SG_WINDOW: 若为正整数，则作为首选窗口长度（若为偶数会减 1 变成奇数），
#   当 SG_WINDOW > 窗口内点数时会被限制为点数并取奇数。设置为 None 则使用自动策略（<=51，且为奇数）。
#   默认使用 180（会在必要时变为 179，以满足奇数要求）。
# - SG_POLYORDER: 多项式阶数，默认 1
SG_WINDOW = 360
SG_POLYORDER = 1

# 卫星和轨道参数 (与 test_method.py 保持一致)
sat = SatelliteParams()
orbit = OrbitPhysicsParams()

# 绘图字体设置
rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
# =============================================

def clean_data():
    """清洗数据：去重、排序、检查缺失/无穷值，保存为新的 Parquet"""
    print("正在清洗数据...")
    df = pd.read_parquet(INPUT_PARQUET)
    df['t_utc'] = pd.to_datetime(df['t_utc'])
    df = df.sort_values('t_utc').reset_index(drop=True)
    df = df.drop_duplicates(subset='t_utc', keep='first')
    
    for col in ['x','y','z','vx','vy','vz']:
        df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['x','y','z','vx','vy','vz'])
    
    deltas = df['t_utc'].diff().dt.total_seconds()
    print(f"时间间隔统计 (秒):\n{deltas.describe(percentiles=[0.1,0.5,0.9])}")
    
    df.to_parquet(CLEANED_PARQUET, index=False)
    print(f"清洗后数据点总数: {len(df)}, 已保存至 {CLEANED_PARQUET}")
    return df

def sliding_window_analysis(df):
    """滑动窗口计算能量法和高斯法（可选DSST）的 Δa 和衰减速率"""
    def supports_kwarg(func, name: str) -> bool:
        return name in inspect.signature(func).parameters

    def build_sg_window(n_points: int) -> int:
        if isinstance(SG_WINDOW, int) and SG_WINDOW > 0:
            desired = min(SG_WINDOW, n_points)
            return desired if (desired % 2 == 1) else max(1, desired - 1)
        return min(51, n_points if (n_points % 2 == 1) else (n_points - 1))

    def call_method(func, *args, **kwargs):
        if not QUIET_METHOD_OUTPUT:
            return func(*args, **kwargs)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return func(*args, **kwargs)

    records = []
    time_index = df["t_utc"].to_numpy()
    t_start = df['t_utc'].iloc[0]
    t_end = df['t_utc'].iloc[-1]
    delta = pd.Timedelta(hours=WINDOW_HOURS)
    step = pd.Timedelta(hours=STEP_HOURS)
    run = RunParams(csv="", hours=WINDOW_HOURS, outdir="")
    energy_cfg = EnergyMethodConfig(run=run, sat=sat, orbit=orbit)
    gauss_cfg = GaussVariationalConfig(run=run, sat=sat, orbit=orbit)
    dsst_cfg = DecayExtractionConfig(run_params=run, sat_params=sat, physics_params=orbit)
    span = t_end - t_start
    total_windows = int(((span - delta) // step) + 1) if span >= delta else 0
    done = 0
    skipped = 0
    failed = 0
    total_cost = 0.0

    global_dsst_sg_df = None
    global_dsst_time_index = None
    if USE_DSST:
        print("正在进行全局 DSST+SG 预计算...")
        try:
            global_hours = max(WINDOW_HOURS, span.total_seconds() / 3600.0)
            global_run = RunParams(csv="", hours=global_hours, outdir="")
            global_dsst_cfg = DecayExtractionConfig(run_params=global_run, sat_params=sat, physics_params=orbit)
            dsst_kwargs = {"gcrs_input": df, "make_plot": False}
            if supports_kwarg(run_dsst_average_analysis, "show_progress"):
                dsst_kwargs["show_progress"] = False
            global_dsst_res = call_method(run_dsst_average_analysis, global_dsst_cfg, **dsst_kwargs)
            global_dsst_df = global_dsst_res["delta_a_df"][["t_hour", "delta_a_m"]].copy()
            global_dsst_df["t_utc"] = t_start + pd.to_timedelta(global_dsst_df["t_hour"], unit="h")
            n_points = len(global_dsst_df)
            if n_points >= 5:
                sg_window = build_sg_window(n_points)
                sg_result = call_method(
                    run_sg_filter_analysis,
                    global_dsst_df[["t_hour", "delta_a_m"]],
                    outdir=str(OUTPUT_DIR),
                    window_length=sg_window,
                    polyorder=SG_POLYORDER,
                    make_plot=False,
                )
                global_dsst_df["delta_a_sg_m"] = sg_result["delta_a_df"]["delta_a_sg_m"].to_numpy()
                global_dsst_sg_df = global_dsst_df
                global_dsst_time_index = global_dsst_sg_df["t_utc"].to_numpy()
                print(f"全局 DSST+SG 预计算完成，点数: {n_points}, SG窗口: {sg_window}")
            else:
                global_dsst_df["delta_a_sg_m"] = np.nan
                global_dsst_sg_df = global_dsst_df
                global_dsst_time_index = global_dsst_sg_df["t_utc"].to_numpy()
                print(f"全局 DSST 点数不足，跳过 SG 预计算: {n_points}")
        except Exception as e:
            print(f"全局 DSST+SG 预计算失败，将不输出 DSST+SG 列: {e}")

    current = t_start
    with tqdm(
        total=total_windows,
        desc="滑动窗口处理",
        unit="window",
        dynamic_ncols=True,
        mininterval=PROGRESS_MIN_INTERVAL,
    ) as pbar:
        def set_status(stage: str, points: int, last_cost: float | None = None):
            avg_cost = (total_cost / done) if done > 0 else 0.0
            if last_cost is None:
                pbar.set_postfix_str(
                    f"method={stage} points={points} ok={done} skip={skipped} fail={failed} avg={avg_cost:.2f}s",
                    refresh=False,
                )
            else:
                pbar.set_postfix_str(
                    f"method={stage} points={points} ok={done} skip={skipped} fail={failed} last={last_cost:.2f}s avg={avg_cost:.2f}s",
                    refresh=False,
                )

        while current + delta <= t_end:
            window_end = current + delta
            left = np.searchsorted(time_index, current.to_datetime64(), side="left")
            right = np.searchsorted(time_index, window_end.to_datetime64(), side="right")
            points = right - left
            if (right - left) < MIN_POINTS:
                skipped += 1
                set_status("skip", points)
                current += step
                pbar.update(1)
                continue
            df_win = df.iloc[left:right].copy()
            
            try:
                t_win_start = time.perf_counter()
                # ---- 能量法 ----
                set_status("energy", points)
                energy_res = call_method(run_energy_method_analysis, energy_cfg, gcrs_input=df_win, make_plot=False, show_progress=False)
                energy_delta_series = energy_res["delta_a_df"]["delta_a_m"]
                delta_a_energy = energy_delta_series.iloc[-1]
                delta_a_energy_rel = delta_a_energy - energy_delta_series.iloc[0]
                
                # ---- 高斯法 ----
                set_status("gauss", points)
                gauss_res = call_method(run_gauss_variational_analysis, gauss_cfg, gcrs_input=df_win, make_plot=False, show_progress=False)
                gauss_delta_series = gauss_res["delta_a_df"]["delta_a_m"]
                delta_a_gauss = gauss_delta_series.iloc[-1]
                delta_a_gauss_rel = delta_a_gauss - gauss_delta_series.iloc[0]
                
                # ---- 全局 DSST+SG 结果按窗口切片 ----
                if USE_DSST:
                    if global_dsst_sg_df is not None and global_dsst_time_index is not None:
                        dsst_left = np.searchsorted(global_dsst_time_index, current.to_datetime64(), side="left")
                        dsst_right = np.searchsorted(global_dsst_time_index, window_end.to_datetime64(), side="right")
                        window_dsst = global_dsst_sg_df.iloc[dsst_left:dsst_right]
                        if not window_dsst.empty:
                            sg_delta_series = window_dsst["delta_a_sg_m"]
                            delta_a_dsst_sg = sg_delta_series.iloc[-1]
                            delta_a_dsst_sg_rel = delta_a_dsst_sg - sg_delta_series.iloc[0]
                            rate_dsst_window = delta_a_dsst_sg_rel / WINDOW_HOURS
                        else:
                            delta_a_dsst_sg = np.nan
                            delta_a_dsst_sg_rel = np.nan
                            rate_dsst_window = np.nan
                    else:
                        delta_a_dsst_sg = np.nan
                        delta_a_dsst_sg_rel = np.nan
                        rate_dsst_window = np.nan
                else:
                    delta_a_dsst_sg = np.nan
                    delta_a_dsst_sg_rel = np.nan
                    rate_dsst = np.nan
                
                done += 1
                win_cost = time.perf_counter() - t_win_start
                total_cost += win_cost
                set_status("done", points, last_cost=win_cost)
                record = {
                    "window_start_utc": current,
                    "window_end_utc": window_end,
                    "delta_a_energy_rel_m": delta_a_energy_rel,
                    "rate_energy_window_m_per_h": delta_a_energy_rel / WINDOW_HOURS if not np.isnan(delta_a_energy_rel) else np.nan,
                    "rate_energy_m_per_h": delta_a_energy_rel / WINDOW_HOURS if not np.isnan(delta_a_energy_rel) else np.nan,
                    "delta_a_gauss_rel_m": delta_a_gauss_rel,
                    "rate_gauss_window_m_per_h": delta_a_gauss_rel / WINDOW_HOURS if not np.isnan(delta_a_gauss_rel) else np.nan,
                    "rate_gauss_m_per_h": delta_a_gauss_rel / WINDOW_HOURS if not np.isnan(delta_a_gauss_rel) else np.nan,
                    "delta_a_dsst_sg_rel_m": delta_a_dsst_sg_rel,
                    "rate_dsst_sg_window_m_per_h": rate_dsst_window,
                    "rate_dsst_sg_m_per_h": rate_dsst_window,
                }
                records.append(record)
                
            except Exception as e:
                failed += 1
                set_status("error", points)
                tqdm.write(f"窗口 {current} ~ {window_end} 处理失败: {e}")
            
            current += step
            pbar.update(1)
    
    df_results = pd.DataFrame(records)
    return df_results


def main():
    # 1. 清洗数据
    if not os.path.exists(CLEANED_PARQUET):
        df_clean = clean_data()
    else:
        print(f"清洗后的文件已存在: {CLEANED_PARQUET}，直接加载")
        df_clean = pd.read_parquet(CLEANED_PARQUET)
    
    # 2. 滑动窗口分析
    print("开始滑动窗口分析...")
    df_results = sliding_window_analysis(df_clean)
    if df_results.empty:
        print("没有成功处理的窗口，请检查数据或参数。")
        return
    
    # 保存结果 CSV
    csv_path = OUTPUT_DIR / "decay_rate_timeseries.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"结果已保存至 {csv_path}, 共 {len(df_results)} 个窗口")
    
if __name__ == "__main__":
    main()
