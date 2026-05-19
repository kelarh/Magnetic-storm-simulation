import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# ================== 配置参数 ==================
INPUT_PARQUET = "champ_2003_oct_dec.parquet"   # 原始合并文件
CLEANED_PARQUET = "champ_2003_oct_dec_cleaned.parquet"  # 清洗后文件
OUTPUT_DIR = Path("sliding_window_results")
OUTPUT_DIR.mkdir(exist_ok=True)

WINDOW_HOURS = 1.0          # 窗口长度 (小时)
STEP_HOURS = 1.0            # 滑动步长 (小时)
MIN_POINTS = 10             # 窗口内最少点数要求
USE_DSST = True             # 是否使用 DSST 方法 (耗时较大，默认关闭)
QUIET_METHOD_OUTPUT = True  # 静默 energy/gauss/dsst 内部打印
PROGRESS_MIN_INTERVAL = 5 # 进度条刷新间隔（秒），减小终端跳动


import matplotlib.dates as mdates  # 引入 Matplotlib 的时间格式工具

def plot_global_decay_rate(csv_res, out_png):
    """从 CSV 结果文件中读取数据，并绘制能量法和高斯法衰减速率的全局折线图"""
    
    df_res = pd.read_csv(csv_res)
    
    # 核心修复 1：把时间列从“字符串”强制转换成真正的“时间戳格式”
    df_res['window_end_utc'] = pd.to_datetime(df_res['window_end_utc'])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df_res['window_end_utc'], df_res['rate_energy_m_per_h'], 
            label='Energy', linewidth=1.5, color='#1f77b4')
    ax.plot(df_res['window_end_utc'], df_res['rate_gauss_m_per_h'], 
            label='Gauss', linewidth=1.5, color='#ff7f0e')
    if USE_DSST:
        ax.plot(df_res['window_end_utc'], df_res['rate_dsst_sg_m_per_h'], 
                label='DSST+SG', linewidth=1.5, color='#2ca02c')
        
    ax.set_xlabel('UTC Time')
    ax.set_ylabel('Decay Rate (m/h)')
    
    title = f'CHAMP Semi-major Axis Decay Rate (window={WINDOW_HOURS}h, step={STEP_HOURS}h)'
    if not USE_DSST:
        title += ' (DSST disabled)'
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 核心修复 2：让 Matplotlib 自动寻找合适的时间间隔（比如几天显示一个刻度），不再死板地全堆上去
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    # 核心修复 3：定义时间显示的格式，比如 "2026-05-20"
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"全局衰减速率图已保存至: {out_png}")

if __name__ == "__main__":

    csv_res = OUTPUT_DIR / "decay_rate_timeseries.csv"
    png_path = OUTPUT_DIR / "decay_rate_global.png"

    plot_global_decay_rate(csv_res, png_path)