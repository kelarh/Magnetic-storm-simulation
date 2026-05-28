"""
plot_omniweb.py

读取 OMNIWeb 导出的 HTML（包含 <pre> 数据块），解析为表格并绘制时间序列图。

用法示例:
    python plot_omniweb.py --input "space_index/OMNIWeb Results.html" --output omni_plot.png

依赖:
    pandas, matplotlib
    pip install pandas matplotlib
"""

import argparse
import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def extract_pre_text(html_text: str) -> str:
    m = re.search(r"<pre>(.*?)</pre>", html_text, re.S | re.I)
    if not m:
        raise ValueError("无法在 HTML 中找到 <pre> ... </pre> 区块")
    return m.group(1)


def parse_pre_block(pre_text: str) -> pd.DataFrame:
    lines = [ln.rstrip() for ln in pre_text.splitlines()]
    # 找到以 YEAR 开头的列头索引
    header_idx = None
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith('YEAR'):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError('未找到以 YEAR 开头的表头行')

    data_lines = lines[header_idx + 1:]
    records = []
    for ln in data_lines:
        if not ln.strip():
            continue
        # 跳过 HTML 标签之类的行
        if ln.strip().startswith('<'):
            break
        parts = ln.split()
        if len(parts) < 6:
            # 如果列数不够，跳过
            continue
        year, doy, hr, c1, c2, c3 = parts[:6]
        records.append({
            'YEAR': int(year),
            'DOY': int(doy),
            'HR': int(hr),
            'Kp_raw': float(c1),
            'Dst_nT': float(c2),
            'F107': float(c3),
        })
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError('解析后无数据')
    # 合成时间戳: 使用 YEAR + DOY (day of year) + hour
    df['time'] = pd.to_datetime(
        df['YEAR'].astype(str)
        + df['DOY'].astype(str).str.zfill(3)
        + df['HR'].astype(str).str.zfill(2),
        format='%Y%j%H'
    )
    df = df.set_index('time')
    return df


def plot_df(df: pd.DataFrame, out_path: Path):
    try:
        plt.style.use('seaborn-darkgrid')
    except Exception:
        plt.style.use('default')
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 8))

    # Kp 原始数值 (OMNI 有时会以整数表示，例如 30->3.0；此脚本保持原样)
    axes[0].plot(df.index, df['Kp_raw'], marker='o', linestyle='-', markersize=3)
    axes[0].set_ylabel('Kp (raw)')

    # Dst (nT)
    axes[1].plot(df.index, df['Dst_nT'], color='C1')
    axes[1].set_ylabel('Dst (nT)')

    # F10.7
    axes[2].plot(df.index, df['F107'], color='C2')
    axes[2].set_ylabel('F10.7')
    axes[2].set_xlabel('Time')

    fig.suptitle('OMNIWeb Extracted Parameters')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.autofmt_xdate()
    fig.savefig(out_path, dpi=150)
    print(f'Figure saved to: {out_path}')


def main():
    p = argparse.ArgumentParser(description='Parse OMNIWeb HTML and plot parameters')
    p.add_argument('--input', '-i', default='space_index/OMNIWeb_Results2003.html', help='输入 HTML 文件路径')
    p.add_argument('--output', '-o', default='space_index/2003.png', help='输出图片文件路径')
    args = p.parse_args()

    html_path = Path(args.input)
    if not html_path.exists():
        raise FileNotFoundError(f'输入文件不存在: {html_path}')

    html_text = html_path.read_text(encoding='windows-1252')
    pre_text = extract_pre_text(html_text)
    df = parse_pre_block(pre_text)
    plot_df(df, Path(args.output))


if __name__ == '__main__':
    main()
