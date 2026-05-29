"""
滑动窗口阻力衰减分析 (CHAMP 数据)
- 先清洗合并后的 Parquet 文件
- 使用 3 天窗口、1 天步长
- 调用能量法、高斯法，可选 DSST+SG (默认关闭)
- 输出每天的 Δa 和衰减速率
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rcParams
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

WINDOW_HOURS = 72.0
WINDOW_DAYS = WINDOW_HOURS / 24.0
STEP_HOURS = 24.0
MIN_POINTS = 10
USE_DSST = False
QUIET_METHOD_OUTPUT = True
PROGRESS_MIN_INTERVAL = 5

SG_WINDOW = 360
SG_POLYORDER = 1

sat = SatelliteParams()
orbit = OrbitPhysicsParams()

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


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


def sliding_window_analysis(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """滑动窗口计算能量法和高斯法（可选 DSST）的 Δa 和衰减速率。"""
    records = []
    time_index = df["t_utc"].to_numpy()
    t_start = df["t_utc"].iloc[0]
    t_end = df["t_utc"].iloc[-1]
    delta = pd.Timedelta(hours=WINDOW_HOURS)
    step = pd.Timedelta(hours=STEP_HOURS)

    span = t_end - t_start
    total_windows = int(((span - delta) // step) + 1) if span >= delta else 0
    current = t_start
    done = skipped = failed = 0
    total_cost = 0.0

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
            if points < MIN_POINTS:
                skipped += 1
                set_status("skip", points)
                current += step
                pbar.update(1)
                continue

            df_win = df.iloc[left:right].copy()

            try:
                t_win_start = time.perf_counter()

                set_status("energy", points)
                energy_cfg = EnergyMethodConfig(run=RunParams(csv="", hours=WINDOW_HOURS, outdir=""), sat=sat, orbit=orbit)
                energy_res = call_method(
                    run_energy_method_analysis,
                    energy_cfg,
                    gcrs_input=df_win,
                    make_plot=False,
                    show_progress=False,
                )
                energy_delta_series = energy_res["delta_a_df"]["delta_a_m"]
                delta_a_energy_rel = energy_delta_series.iloc[-1] - energy_delta_series.iloc[0]

                set_status("gauss", points)
                gauss_cfg = GaussVariationalConfig(run=RunParams(csv="", hours=WINDOW_HOURS, outdir=""), sat=sat, orbit=orbit)
                gauss_res = call_method(
                    run_gauss_variational_analysis,
                    gauss_cfg,
                    gcrs_input=df_win,
                    make_plot=False,
                    show_progress=False,
                )
                gauss_delta_series = gauss_res["delta_a_df"]["delta_a_m"]
                delta_a_gauss_rel = gauss_delta_series.iloc[-1] - gauss_delta_series.iloc[0]

                if USE_DSST:
                    set_status("dsst", points)
                    dsst_cfg = DecayExtractionConfig(
                        run_params=RunParams(csv="", hours=WINDOW_HOURS, outdir=""),
                        sat_params=sat,
                        physics_params=orbit,
                    )
                    dsst_kwargs = {"gcrs_input": df_win, "make_plot": False}
                    if supports_kwarg(run_dsst_average_analysis, "show_progress"):
                        dsst_kwargs["show_progress"] = False
                    dsst_res = call_method(run_dsst_average_analysis, dsst_cfg, **dsst_kwargs)
                    dsst_df = dsst_res["delta_a_df"][["t_hour", "delta_a_m"]].copy()
                    dsst_df["t_utc"] = df_win["t_utc"].iloc[0] + pd.to_timedelta(dsst_df["t_hour"], unit="h")
                    if len(dsst_df) >= 5:
                        sg_window = build_sg_window(len(dsst_df))
                        sg_res = call_method(
                            run_sg_filter_analysis,
                            dsst_df[["t_hour", "delta_a_m"]],
                            outdir=str(output_dir),
                            window_length=sg_window,
                            polyorder=SG_POLYORDER,
                            make_plot=False,
                        )
                        dsst_df["delta_a_sg_m"] = sg_res["delta_a_df"]["delta_a_sg_m"].to_numpy()
                    else:
                        dsst_df["delta_a_sg_m"] = np.nan
                    delta_a_dsst_sg_rel = dsst_df["delta_a_sg_m"].iloc[-1] - dsst_df["delta_a_sg_m"].iloc[0]
                else:
                    delta_a_dsst_sg_rel = np.nan

                done += 1
                win_cost = time.perf_counter() - t_win_start
                total_cost += win_cost
                set_status("done", points, last_cost=win_cost)
                records.append(
                    {
                        "window_start_utc": current,
                        "window_end_utc": window_end,
                        "delta_a_energy_day_m": delta_a_energy_rel / WINDOW_DAYS if not np.isnan(delta_a_energy_rel) else np.nan,
                        "rate_energy_m_per_day": delta_a_energy_rel / WINDOW_DAYS if not np.isnan(delta_a_energy_rel) else np.nan,
                        "delta_a_gauss_day_m": delta_a_gauss_rel / WINDOW_DAYS if not np.isnan(delta_a_gauss_rel) else np.nan,
                        "rate_gauss_m_per_day": delta_a_gauss_rel / WINDOW_DAYS if not np.isnan(delta_a_gauss_rel) else np.nan,
                        "delta_a_dsst_sg_day_m": delta_a_dsst_sg_rel / WINDOW_DAYS if not np.isnan(delta_a_dsst_sg_rel) else np.nan,
                        "rate_dsst_sg_m_per_day": delta_a_dsst_sg_rel / WINDOW_DAYS if not np.isnan(delta_a_dsst_sg_rel) else np.nan,
                    }
                )

            except Exception as exc:
                failed += 1
                set_status("error", points)
                tqdm.write(f"窗口 {current} ~ {window_end} 处理失败: {exc}")

            current += step
            pbar.update(1)

    print(
        f"窗口完成: ok={done} skip={skipped} fail={failed} avg={total_cost / done:.2f}s"
        if done > 0
        else "窗口完成: 无成功窗口"
    )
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

    df_clean = pd.read_parquet(input_for_analysis)
    df_clean["t_utc"] = pd.to_datetime(df_clean["t_utc"])
    df_clean = df_clean.sort_values("t_utc").reset_index(drop=True)

    print("开始滑动窗口分析...")
    df_results = sliding_window_analysis(df_clean, output_dir)
    if df_results.empty:
        print("没有成功处理的窗口，请检查数据或参数。")
        return

    df_results.to_csv(out_csv, index=False)
    print(f"结果已保存至 {out_csv}, 共 {len(df_results)} 个窗口")


if __name__ == "__main__":
    main()
