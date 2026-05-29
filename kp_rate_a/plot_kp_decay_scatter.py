from __future__ import annotations

from pathlib import Path
import argparse

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd


matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False



def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise SystemExit(f"无法读取 CSV 文件 {path}: {exc}") from exc


def parse_time_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if df[col].notna().any():
                return col
    raise SystemExit(f"未找到可解析的时间列，候选字段: {', '.join(candidates)}")


BIN_HOURS = 1


def build_binned_omni_table(omni_df: pd.DataFrame, xvar: str) -> pd.DataFrame:
    """Return a DataFrame with columns ['bin_time', xcol] where bin_time is the
    BIN_HOURS-floor timestamp and xcol depends on xvar ('Kp' -> 'kp',
    'Dst' -> 'dst_bin_mean')."""
    time_col = parse_time_column(omni_df, ["time", "datetime", "utc_time", "UTC", "date_time"])

    if xvar.lower() == "kp":
        kp_col = "Kp"
        if kp_col not in omni_df.columns and "Kp_raw" in omni_df.columns:
            omni_df[kp_col] = pd.to_numeric(omni_df["Kp_raw"], errors="coerce") / 10.0
        elif kp_col in omni_df.columns:
            omni_df[kp_col] = pd.to_numeric(omni_df[kp_col], errors="coerce")
        else:
            raise SystemExit("OMNI 表中未找到 Kp 或 Kp_raw 列")

        df = (
            omni_df[[time_col, kp_col]]
            .dropna(subset=[time_col, kp_col])
            .assign(bin_time=lambda frame: frame[time_col].dt.floor(f"{BIN_HOURS}h"))
            .groupby("bin_time", as_index=False)[kp_col]
            .max()
            .rename(columns={kp_col: "kp"})[["bin_time", "kp"]]
        )
        return df

    # Dst path
    dst_candidates = ["Dst", "Dst_nT", "Dst_nT"]
    dst_col = None
    for cand in dst_candidates:
        if cand in omni_df.columns:
            dst_col = cand
            break
    if dst_col is None:
        # try lowercase
        for c in omni_df.columns:
            if c.lower().startswith("dst"):
                dst_col = c
                break
    if dst_col is None:
        raise SystemExit("OMNI 表中未找到 Dst 列")

    omni_df[dst_col] = pd.to_numeric(omni_df[dst_col], errors="coerce")
    df = (
        omni_df[[time_col, dst_col]]
        .dropna(subset=[time_col, dst_col])
        .assign(bin_time=lambda frame: frame[time_col].dt.floor(f"{BIN_HOURS}h"))
        .groupby("bin_time", as_index=False)[dst_col]
        .mean()
        .rename(columns={dst_col: "dst_bin_mean"})
    )
    return df


def pick_decay_column(df: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in df.columns:
            raise SystemExit(f"衰减率列不存在: {requested}")
        return requested

    preferred = [
        "energy_rate_m_per_day",
        "energy_rate_m_per_h",
        "rate_energy_m_per_day",
        "rate_energy_m_per_h",
    ]
    for col in preferred:
        if col in df.columns:
            return col

    rate_cols = [c for c in df.columns if c.startswith("energy_rate_") or c.startswith("rate_energy_")]
    if rate_cols:
        return rate_cols[0]

    raise SystemExit("衰减率表中未找到 rate_* 列")


def build_decay_table(decay_df: pd.DataFrame, date_column: str, decay_column: str, use_abs: bool) -> pd.DataFrame:
    if date_column not in decay_df.columns:
        raise SystemExit(f"衰减率表中未找到时间列: {date_column}")

    decay_df = decay_df.copy()
    decay_df[date_column] = pd.to_datetime(decay_df[date_column], errors="coerce")
    decay_df[decay_column] = pd.to_numeric(decay_df[decay_column], errors="coerce")
    if use_abs:
        decay_df[decay_column] = decay_df[decay_column].abs()
    decay_df = decay_df.dropna(subset=[date_column, decay_column])

    return (
        decay_df.assign(bin_time=lambda frame: frame[date_column].dt.floor(f"{BIN_HOURS}h"))
        .groupby("bin_time", as_index=False)[decay_column]
        .mean()
        .rename(columns={decay_column: "decay_rate"})
    )


def plot_scatter(merged: pd.DataFrame, out_png: Path, decay_label: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(merged["kp"], merged["rate_a"], s=28, alpha=0.8, color="#1f77b4", edgecolors="none")

    ax.set_xlabel("kp")
    ax.set_ylabel(decay_label)
    ax.set_title(f"kp 与 rate_a 散点图（一小时分辨率，Kp 延后 {6} 小时）")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"按 {BIN_HOURS} 小时 Kp 与衰减率绘制散点图")
    workspace_root = Path(__file__).resolve().parents[1]
    default_omni = workspace_root / "space_index" / "OMNIWeb_Results2003.csv"
    default_decay = workspace_root / "CHAMP_2003" / "result" / "CHAMP_2003.csv"
    default_output = workspace_root / "kp_rate_a" / "result"

    parser.add_argument("omni_csv", nargs="?", default=None, help="OMNIWeb CSV 路径（可选位置参数）")
    parser.add_argument("decay_csv", nargs="?", default=None, help="衰减率 CSV 路径（可选位置参数）")
    parser.add_argument("--input", "-i", "--omni-csv", dest="omni_csv_flag", default=None, help="OMNIWeb CSV 路径")
    parser.add_argument("--decay-csv", dest="decay_csv_flag", default=None, help="衰减率 CSV 路径")
    parser.add_argument("--decay-column", default=None, help="要绘制的衰减率列，默认自动选择")
    parser.add_argument("--date-column", default="window_end_utc", help="衰减率表中的时间列，默认 window_end_utc")
    parser.add_argument("--output-dir", default=None, help="输出目录，默认 kp_rate_a\\result")
    parser.add_argument("--save-merged-csv", action="store_true", help="同时保存合并后的中间 CSV")
    args = parser.parse_args()

    args.omni_csv = args.omni_csv_flag or args.omni_csv or str(default_omni)
    args.decay_csv = args.decay_csv_flag or args.decay_csv or str(default_decay)
    args.output_dir = args.output_dir or str(default_output)
    return args


def main() -> None:
    args = parse_args()

    omni_csv = Path(args.omni_csv)
    decay_csv = Path(args.decay_csv)
    if not omni_csv.exists():
        raise SystemExit(f"找不到 OMNI 文件: {omni_csv}")
    if not decay_csv.exists():
        raise SystemExit(f"找不到衰减率文件: {decay_csv}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    omni_df = read_csv(omni_csv)
    decay_df = read_csv(decay_csv)

    omni_binned = build_binned_omni_table(omni_df, "Kp")
    decay_column = pick_decay_column(decay_df, args.decay_column)
    decay_table = build_decay_table(decay_df, args.date_column, decay_column, use_abs=False)
    merged = pd.merge(omni_binned, decay_table, on="bin_time", how="inner")
    merged = merged.rename(columns={"decay_rate": "rate_a"}).dropna(subset=["kp", "rate_a"])
    if merged.empty:
        raise SystemExit(f"按 {BIN_HOURS} 小时合并后没有可绘制的数据，请检查两个表的时间范围是否一致")

    merged = merged.sort_values("bin_time")

    out_png = output_dir / f"{omni_csv.stem}_vs_{decay_csv.stem}_rate_a_scatter.png"
    decay_label = "rate_a"
    plot_scatter(merged, out_png, decay_label=decay_label)
    print(f"散点图已保存至: {out_png}")

    if args.save_merged_csv:
        out_csv = output_dir / f"{omni_csv.stem}_vs_{decay_csv.stem}_rate_a_scatter.csv"
        merged.to_csv(out_csv, index=False)
        print(f"合并后的中间 CSV 已保存至: {out_csv}")


if __name__ == "__main__":
    main()