from pathlib import Path

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


WINDOW_HOURS = 1.0
STEP_HOURS = 1.0
USE_DSST = False


def read_result_csv(csv_path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(csv_path)
    except Exception as exc:
        print(f"无法读取 CSV 文件 {csv_path}: {exc}")
        return None


def resolve_time_column(df: pd.DataFrame) -> str | None:
    for cand in [
        "window_end_utc",
        "window_end",
        "window_end_time",
        "end_utc",
        "window_center_utc",
        "window_start_utc",
        "t_utc",
    ]:
        if cand in df.columns:
            return cand
    return None


def ensure_time_column(df: pd.DataFrame) -> str | None:
    time_col = resolve_time_column(df)
    if time_col is None:
        print("CSV 中未发现时间列 (尝试过多种候选字段)")
        return None
    df[time_col] = pd.to_datetime(df[time_col])
    return time_col


def show_dsst(use_dsst: bool | None) -> bool:
    return USE_DSST if use_dsst is None else bool(use_dsst)


def friendly_label(col: str) -> str:
    base = col[len("rate_") :] if col.startswith("rate_") else col
    parts = base.split("_")
    return parts[0].capitalize() if parts else col


def delta_label(col: str) -> str:
    method = col.split("_", 1)[0].capitalize() if "_" in col else col.capitalize()
    if "from_initial" in col:
        return f"{method} (init)"
    if "window" in col:
        return f"{method} (window)"
    return method


def plot_series_collection(
    ax,
    df: pd.DataFrame,
    time_col: str,
    columns: list[tuple[str, str, str | None]],
    use_dsst: bool | None = None,
) -> int:
    plotted = 0
    for col, label, color in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.dropna().empty:
            continue
        if "dsst" in col.lower() and not show_dsst(use_dsst):
            continue
        plot_kwargs = {"label": label, "linewidth": 1.2}
        if color is not None:
            plot_kwargs["color"] = color
        ax.plot(df[time_col], series, **plot_kwargs)
        plotted += 1
    return plotted


def apply_time_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))


def dedupe_legend(ax, ncol: int = 1) -> None:
    handles, labels = ax.get_legend_handles_labels()
    seen: set[str] = set()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label in seen or not label:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    if unique_handles:
        ax.legend(unique_handles, unique_labels, ncol=ncol)


def plot_global_decay_rate(csv_res: Path, out_png: Path, use_dsst: bool | None = None) -> None:
    df_res = read_result_csv(csv_res)
    if df_res is None:
        return

    time_col = ensure_time_column(df_res)
    if time_col is None:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    plotted = plot_series_collection(
        ax,
        df_res,
        time_col,
        [
            ("rate_energy_m_per_h", "Energy", "#1f77b4"),
            ("rate_gauss_m_per_h", "Gauss", "#ff7f0e"),
            ("rate_dsst_sg_m_per_h", "DSST+SG", "#2ca02c"),
        ],
        use_dsst=use_dsst,
    )

    if plotted == 0:
        print(f"在 {csv_res} 中未发现可绘制的速率列（或数据全为 NaN）")
        plt.close(fig)
        return

    ax.set_xlabel("UTC Time")
    ax.set_ylabel("Decay Rate (m/h)")
    ax.set_title(f"CHAMP Semi-major Axis Decay Rate (window={WINDOW_HOURS}h, step={STEP_HOURS}h)")
    dedupe_legend(ax)
    ax.grid(alpha=0.3)
    apply_time_axis(ax)
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"全局衰减速率图已保存至: {out_png}")


def plot_rate_and_delta(csv_res: Path, out_png_rate: Path, out_png_delta: Path, use_dsst: bool | None = None) -> None:
    df_res = read_result_csv(csv_res)
    if df_res is None:
        return

    time_col = ensure_time_column(df_res)
    if time_col is None:
        return

    rate_cols = [c for c in df_res.columns if c.endswith("_m_per_h") or c.startswith("rate_")]
    delta_cols = [c for c in df_res.columns if ("delta" in c or "Delta" in c) and c.endswith("_m") and not c.endswith("_m_per_h")]

    fig_r, ax_r = plt.subplots(figsize=(12, 6))
    plotted_rate = plot_series_collection(
        ax_r,
        df_res,
        time_col,
        [(col, friendly_label(col), None) for col in rate_cols],
        use_dsst=use_dsst,
    )
    if plotted_rate == 0:
        print(f"未在 {csv_res} 中找到可绘制的速率列")
    else:
        ax_r.set_xlabel("UTC Time")
        ax_r.set_ylabel("Decay Rate (m/h)")
        ax_r.set_title(f"Windowed Decay Rate (window={WINDOW_HOURS}h step={STEP_HOURS}h)")
        dedupe_legend(ax_r, ncol=2)
        ax_r.grid(alpha=0.3)
        apply_time_axis(ax_r)
        fig_r.autofmt_xdate(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(out_png_rate, dpi=180)
            print(f"速率图已保存: {out_png_rate}")
        except Exception as exc:
            print(f"保存速率图失败: {exc}")
    plt.close(fig_r)

    fig_d, ax_d = plt.subplots(figsize=(12, 6))
    plotted_delta = plot_series_collection(
        ax_d,
        df_res,
        time_col,
        [(col, delta_label(col), None) for col in delta_cols],
        use_dsst=use_dsst,
    )
    if plotted_delta == 0:
        print(f"未在 {csv_res} 中找到可绘制的衰减量列")
    else:
        ax_d.set_xlabel("UTC Time")
        ax_d.set_ylabel("Delta a (m)")
        ax_d.set_title(f"Delta a (window={WINDOW_HOURS}h step={STEP_HOURS}h)")
        dedupe_legend(ax_d, ncol=2)
        ax_d.grid(alpha=0.3)
        apply_time_axis(ax_d)
        fig_d.autofmt_xdate(rotation=45)
        plt.tight_layout()
        try:
            plt.savefig(out_png_delta, dpi=180)
            print(f"衰减量图已保存: {out_png_delta}")
        except Exception as exc:
            print(f"保存衰减量图失败: {exc}")
    plt.close(fig_d)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制窗口滑动结果")
    parser.add_argument("--input_csv", dest="input_csv_flag", help="输入 CSV 文件路径")
    parser.add_argument("--output-dir", default=None, help="输出目录，默认是输入文件同目录")
    args = parser.parse_args()
    input_csv = args.input_csv_flag or args.input_csv
    if not input_csv:
        parser.error("必须提供输入 CSV 文件路径，可使用位置参数或 --input_csv")
    args.input_csv = input_csv
    return args


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        print(f"找不到输入文件: {input_csv}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    png_rate = output_dir / f"{input_csv.stem}_decay_rate.png"
    png_delta = output_dir / f"{input_csv.stem}_delta_a.png"

    plot_rate_and_delta(input_csv, png_rate, png_delta)


if __name__ == "__main__":
    main()