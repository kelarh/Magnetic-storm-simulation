"""
全局先算再窗口滑动的衰减分析脚本。

接口：
- 输入文件：作为命令行参数传入
- 输出目录：默认在输入文件同级目录下创建 result 文件夹

行为：
- 方法计算阶段显示进度条
- 窗口滑动阶段不显示进度条
"""

from __future__ import annotations

import argparse
import contextlib
import io
import inspect
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from decay_analyzer.data.params_config import (
    DecayExtractionConfig,
    EnergyMethodConfig,
    GaussVariationalConfig,
    OrbitPhysicsParams,
    RunParams,
    SatelliteParams,
)
from decay_analyzer.methods.dsst import run_dsst_average_analysis
from decay_analyzer.methods.energy import run_energy_method_analysis
from decay_analyzer.methods.gauss import run_gauss_variational_analysis
from decay_analyzer.methods.sg_filter import run_sg_filter_analysis


DEFAULT_INPUT_PARQUET = Path("GRACE-FO_2024/GRACE-FO_2024.parquet")

WINDOW_HOURS = 1.5
STEP_HOURS = 1.5
MIN_POINTS = 10
USE_DSST = False
QUIET_METHOD_OUTPUT = False

SG_WINDOW = 360
SG_POLYORDER = 1

sat = SatelliteParams()
orbit = OrbitPhysicsParams()


def clean_data(input_parquet: Path) -> Path:
    """清洗原始 Parquet：按时间排序、去重、过滤无穷/缺失值，并保存为新文件。"""
    cleaned_parquet = input_parquet.with_name(f"{input_parquet.stem}_cleaned.parquet")
    print("正在清洗数据...")
    df = pd.read_parquet(input_parquet)
    df["t_utc"] = pd.to_datetime(df["t_utc"])
    df = df.sort_values("t_utc").reset_index(drop=True)
    df = df.drop_duplicates(subset="t_utc", keep="first")

    df = df.replace([np.inf, -np.inf], np.nan)
    required_cols = [c for c in ["x", "y", "z", "vx", "vy", "vz"] if c in df.columns]
    if required_cols:
        df = df.dropna(subset=required_cols)

    deltas = df["t_utc"].diff().dt.total_seconds()
    print(f"时间间隔统计 (秒):\n{deltas.describe(percentiles=[0.1, 0.5, 0.9])}")

    df.to_parquet(cleaned_parquet, index=False)
    print(f"清洗后数据点总数: {len(df)}, 已保存至 {cleaned_parquet}")
    return cleaned_parquet


def supports_kwarg(func, name: str) -> bool:
    return name in inspect.signature(func).parameters


def call_method(func, *args, **kwargs):
    if not QUIET_METHOD_OUTPUT:
        return func(*args, **kwargs)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return func(*args, **kwargs)


def build_sg_window(n_points: int) -> int:
    if isinstance(SG_WINDOW, int) and SG_WINDOW > 0:
        desired = min(SG_WINDOW, n_points)
        return desired if desired % 2 == 1 else max(1, desired - 1)
    return min(51, n_points if n_points % 2 == 1 else n_points - 1)


def build_output_paths(input_parquet: Path, output_dir: Path | None = None) -> tuple[Path, Path]:
    base_dir = output_dir if output_dir is not None else (input_parquet.parent / "result")
    base_dir.mkdir(parents=True, exist_ok=True)
    output_csv = base_dir / f"{input_parquet.stem}.csv"
    return base_dir, output_csv


def sliding_global_then_window(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    records = []
    time_index = df["t_utc"].to_numpy()
    t_start = df["t_utc"].iloc[0]
    t_end = df["t_utc"].iloc[-1]
    delta = pd.Timedelta(hours=WINDOW_HOURS)
    step = pd.Timedelta(hours=STEP_HOURS)

    span = t_end - t_start
    total_windows = int(((span - delta) // step) + 1) if span >= delta else 0

    method_total = 2 + (1 if USE_DSST else 0)
    method_pbar = tqdm(total=method_total, desc="方法计算", unit="method", dynamic_ncols=True)

    global_energy_df = None
    global_energy_time_idx = None
    global_gauss_df = None
    global_gauss_time_idx = None
    global_dsst_sg_df = None
    global_dsst_time_idx = None
    global_energy_initial = np.nan
    global_gauss_initial = np.nan
    global_dsst_initial = np.nan

    global_hours = max(WINDOW_HOURS, span.total_seconds() / 3600.0)
    global_run = RunParams(csv="", hours=global_hours, outdir="")

    try:
        print("开始全局能量法预计算...")
        global_energy_cfg = EnergyMethodConfig(run=global_run, sat=sat, orbit=orbit)
        en_res = call_method(
            run_energy_method_analysis,
            global_energy_cfg,
            gcrs_input=df,
            make_plot=False,
            show_progress=False,
        )
        en_df = en_res["delta_a_df"][["t_hour", "delta_a_m"]].copy()
        en_df["t_utc"] = t_start + pd.to_timedelta(en_df["t_hour"], unit="h")
        global_energy_df = en_df
        global_energy_time_idx = en_df["t_utc"].to_numpy()
        global_energy_initial = en_df["delta_a_m"].iloc[0] if len(en_df) > 0 else np.nan
        print(f"全局能量法完成，点数={len(en_df)}")
    except Exception as exc:
        print(f"全局能量法预计算失败: {exc}")
    finally:
        method_pbar.update(1)

    try:
        print("开始全局高斯法预计算...")
        global_gauss_cfg = GaussVariationalConfig(run=global_run, sat=sat, orbit=orbit)
        ga_res = call_method(
            run_gauss_variational_analysis,
            global_gauss_cfg,
            gcrs_input=df,
            make_plot=False,
            show_progress=False,
        )
        ga_df = ga_res["delta_a_df"][["t_hour", "delta_a_m"]].copy()
        ga_df["t_utc"] = t_start + pd.to_timedelta(ga_df["t_hour"], unit="h")
        global_gauss_df = ga_df
        global_gauss_time_idx = ga_df["t_utc"].to_numpy()
        global_gauss_initial = ga_df["delta_a_m"].iloc[0] if len(ga_df) > 0 else np.nan
        print(f"全局高斯法完成，点数={len(ga_df)}")
    except Exception as exc:
        print(f"全局高斯法预计算失败: {exc}")
    finally:
        method_pbar.update(1)

    if USE_DSST:
        try:
            print("开始全局 DSST+SG 预计算...")
            global_cfg = DecayExtractionConfig(run_params=global_run, sat_params=sat, physics_params=orbit)
            dsst_kwargs = {"gcrs_input": df, "make_plot": False}
            if supports_kwarg(run_dsst_average_analysis, "show_progress"):
                dsst_kwargs["show_progress"] = False
            global_res = call_method(run_dsst_average_analysis, global_cfg, **dsst_kwargs)
            global_df = global_res["delta_a_df"][["t_hour", "delta_a_m"]].copy()
            global_df["t_utc"] = t_start + pd.to_timedelta(global_df["t_hour"], unit="h")

            if len(global_df) >= 5:
                sg_window = build_sg_window(len(global_df))
                sg_res = call_method(
                    run_sg_filter_analysis,
                    global_df[["t_hour", "delta_a_m"]],
                    outdir=str(output_dir),
                    window_length=sg_window,
                    polyorder=SG_POLYORDER,
                    make_plot=False,
                )
                global_df["delta_a_sg_m"] = sg_res["delta_a_df"]["delta_a_sg_m"].to_numpy()
            else:
                global_df["delta_a_sg_m"] = np.nan

            global_dsst_sg_df = global_df
            global_dsst_time_idx = global_df["t_utc"].to_numpy()
            global_dsst_initial = global_df["delta_a_m"].iloc[0] if len(global_df) > 0 else np.nan
            print(f"全局 DSST+SG 完成，点数={len(global_df)}, SG_window={build_sg_window(len(global_df))}")
        except Exception as exc:
            print(f"全局 DSST+SG 预计算失败: {exc}")
            global_dsst_sg_df = None
        finally:
            method_pbar.update(1)

    method_pbar.close()

    current = t_start
    done = skipped = failed = 0
    total_cost = 0.0

    while current + delta <= t_end:
        window_end = current + delta
        left = np.searchsorted(time_index, current.to_datetime64(), side="left")
        right = np.searchsorted(time_index, window_end.to_datetime64(), side="right")
        points = right - left
        if points < MIN_POINTS:
            skipped += 1
            current += step
            continue

        try:
            t0 = time.perf_counter()

            if global_energy_df is not None and global_energy_time_idx is not None:
                e_left = np.searchsorted(global_energy_time_idx, current.to_datetime64(), side="left")
                e_right = np.searchsorted(global_energy_time_idx, window_end.to_datetime64(), side="right")
                e_wnd = global_energy_df.iloc[e_left:e_right]
                if not e_wnd.empty:
                    e_series = e_wnd["delta_a_m"]
                    delta_a_energy = e_series.iloc[-1]
                    delta_a_energy_rel = delta_a_energy - e_series.iloc[0]
                    e_hours = (e_wnd["t_utc"].iloc[-1] - e_wnd["t_utc"].iloc[0]).total_seconds() / 3600.0
                else:
                    delta_a_energy = np.nan
                    delta_a_energy_rel = np.nan
                    e_hours = np.nan
            else:
                delta_a_energy = np.nan
                delta_a_energy_rel = np.nan
                e_hours = np.nan

            if global_gauss_df is not None and global_gauss_time_idx is not None:
                g_left = np.searchsorted(global_gauss_time_idx, current.to_datetime64(), side="left")
                g_right = np.searchsorted(global_gauss_time_idx, window_end.to_datetime64(), side="right")
                g_wnd = global_gauss_df.iloc[g_left:g_right]
                if not g_wnd.empty:
                    g_series = g_wnd["delta_a_m"]
                    delta_a_gauss = g_series.iloc[-1]
                    delta_a_gauss_rel = delta_a_gauss - g_series.iloc[0]
                    g_hours = (g_wnd["t_utc"].iloc[-1] - g_wnd["t_utc"].iloc[0]).total_seconds() / 3600.0
                else:
                    delta_a_gauss = np.nan
                    delta_a_gauss_rel = np.nan
                    g_hours = np.nan
            else:
                delta_a_gauss = np.nan
                delta_a_gauss_rel = np.nan
                g_hours = np.nan

            if global_dsst_sg_df is not None and global_dsst_time_idx is not None:
                d_left = np.searchsorted(global_dsst_time_idx, current.to_datetime64(), side="left")
                d_right = np.searchsorted(global_dsst_time_idx, window_end.to_datetime64(), side="right")
                d_wnd = global_dsst_sg_df.iloc[d_left:d_right]
                if not d_wnd.empty:
                    d_series = d_wnd["delta_a_sg_m"]
                    delta_a_dsst_sg = d_series.iloc[-1]
                    delta_a_dsst_sg_rel = delta_a_dsst_sg - d_series.iloc[0]
                    d_hours = (d_wnd["t_utc"].iloc[-1] - d_wnd["t_utc"].iloc[0]).total_seconds() / 3600.0
                else:
                    delta_a_dsst_sg = np.nan
                    delta_a_dsst_sg_rel = np.nan
                    d_hours = np.nan
            else:
                delta_a_dsst_sg = np.nan
                delta_a_dsst_sg_rel = np.nan
                d_hours = np.nan

            def _window_rate(delta_rel, hours):
                return (delta_rel / hours) if (hours and not np.isnan(delta_rel) and hours > 0) else np.nan

            def _from_initial(delta_val, global_init):
                if pd.isna(delta_val) or pd.isna(global_init):
                    return np.nan
                return delta_val - global_init

            records.append(
                {
                    "window_start_utc": current,
                    "window_end_utc": window_end,
                    "energy_delta_from_initial_m": _from_initial(delta_a_energy, global_energy_initial),
                    "energy_delta_window_m": delta_a_energy_rel,
                    "energy_rate_m_per_h": _window_rate(delta_a_energy_rel, e_hours),
                    "gauss_delta_from_initial_m": _from_initial(delta_a_gauss, global_gauss_initial),
                    "gauss_delta_window_m": delta_a_gauss_rel,
                    "gauss_rate_m_per_h": _window_rate(delta_a_gauss_rel, g_hours),
                    "dsst_delta_from_initial_m": _from_initial(delta_a_dsst_sg, global_dsst_initial),
                    "dsst_delta_window_m": delta_a_dsst_sg_rel,
                    "dsst_rate_m_per_h": _window_rate(delta_a_dsst_sg_rel, d_hours),
                }
            )
            done += 1
            total_cost += time.perf_counter() - t0
        except Exception as exc:
            failed += 1
            tqdm.write(f"窗口 {current} ~ {window_end} 失败: {exc}")

        current += step

    print(f"窗口完成: ok={done} skip={skipped} fail={failed} avg={total_cost / done:.2f}s" if done > 0 else "窗口完成: 无成功窗口")
    return pd.DataFrame(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全局先算再窗口滑动的衰减分析脚本")
    parser.add_argument("input_file", nargs="?", default=str(DEFAULT_INPUT_PARQUET), help="输入 parquet 文件路径")
    parser.add_argument("--output-dir", default=None, help="输出目录，默认是输入文件同级目录下的 result")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_parquet = Path(args.input_file)
    if not input_parquet.exists():
        print(f"找不到输入文件: {input_parquet}")
        return

    output_dir, out_csv = build_output_paths(input_parquet, Path(args.output_dir) if args.output_dir else None)

    cleaned_parquet = input_parquet.with_name(f"{input_parquet.stem}_cleaned.parquet")
    if cleaned_parquet.exists():
        print(f"清洗后的文件已存在: {cleaned_parquet}，直接加载")
        input_for_analysis = cleaned_parquet
    else:
        input_for_analysis = clean_data(input_parquet)

    df = pd.read_parquet(input_for_analysis)
    df["t_utc"] = pd.to_datetime(df["t_utc"])
    df = df.sort_values("t_utc").reset_index(drop=True)

    print("开始全局先算再窗口滑动分析...")
    df_res = sliding_global_then_window(df, output_dir)
    if df_res.empty:
        print("没有生成窗口结果")
        return

    df_res.to_csv(out_csv, index=False)
    print(f"结果已保存: {out_csv}，窗口数: {len(df_res)}")


if __name__ == "__main__":
    main()