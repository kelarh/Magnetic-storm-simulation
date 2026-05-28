import os
import glob
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from decay_analyzer.data.sp3_gcrf import process_sp3_to_gcrf_csv   # 根据你的实际导入调整

# ========== 配置 ==========
SP3_ROOT = "./GRACE-FO_2024/sp3/2024"  # SP3 文件根目录 
CSV_OUTPUT_DIR = "./csv_temp"      # 中间 CSV 存放目录
MERGED_OUTPUT = "./champ_2003_oct_dec.parquet"
USE_MULTIPROCESSING = True
MAX_WORKERS = 4
# ==========================

def find_all_sp3_files(root_dir):
    pattern = os.path.join(root_dir, "**", "*.sp3")
    return glob.glob(pattern, recursive=True)

def process_one_sp3(sp3_path, csv_dir=None):
    """处理单个 SP3 文件，返回 DataFrame"""
    try:
        if csv_dir:
            rel_path = os.path.relpath(sp3_path, SP3_ROOT)
            csv_path = os.path.join(csv_dir, rel_path).replace(".sp3", ".csv")
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            result_csv = process_sp3_to_gcrf_csv(sp3_path, output_csv_path=csv_path)
        else:
            result_csv = process_sp3_to_gcrf_csv(sp3_path)
        df = pd.read_csv(result_csv)
        # 添加元数据
        parts = sp3_path.split(os.sep)
        if "2003" in parts:
            idx = parts.index("2003")
            if len(parts) > idx + 1:
                doy = parts[idx + 1]
                df["doy"] = int(doy)
                df["date"] = pd.to_datetime(f"2003-{doy}", format="%Y-%j")
        df["sp3_file"] = os.path.basename(sp3_path)
        return df
    except Exception as e:
        # 错误信息会单独打印，不影响进度条
        tqdm.write(f"处理失败: {sp3_path} -> {e}")
        return None

def main():
    sp3_files = find_all_sp3_files(SP3_ROOT)
    print(f"找到 {len(sp3_files)} 个 SP3 文件")

    if not sp3_files:
        return

    if CSV_OUTPUT_DIR:
        os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)

    all_dfs = []

    if USE_MULTIPROCESSING:
        # 多进程 + 进度条（使用 as_completed）
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_one_sp3, sp3, CSV_OUTPUT_DIR): sp3 for sp3 in sp3_files}
            # tqdm 包装 as_completed
            with tqdm(total=len(sp3_files), desc="处理 SP3 文件", unit="file") as pbar:
                for future in as_completed(futures):
                    df = future.result()
                    if df is not None:
                        all_dfs.append(df)
                    pbar.update(1)
    else:
        # 单进程 + 进度条（直接迭代）
        for sp3 in tqdm(sp3_files, desc="处理 SP3 文件", unit="file"):
            df = process_one_sp3(sp3, CSV_OUTPUT_DIR)
            if df is not None:
                all_dfs.append(df)

    if not all_dfs:
        print("没有成功处理的数据")
        return

    merged_df = pd.concat(all_dfs, ignore_index=True)

    # 按时间排序（假设有 UTC 列）
    time_col = None
    for col in ['UTC', 'datetime', 'time', 'Timestamp']:
        if col in merged_df.columns:
            time_col = col
            break
    if time_col:
        merged_df[time_col] = pd.to_datetime(merged_df[time_col])
        merged_df.sort_values(time_col, inplace=True)

    # 保存
    if MERGED_OUTPUT.endswith(".parquet"):
        merged_df.to_parquet(MERGED_OUTPUT, index=False)
    else:
        merged_df.to_csv(MERGED_OUTPUT, index=False)

    print(f"合并数据已保存至: {MERGED_OUTPUT}")
    print(f"总行数: {len(merged_df)}")

if __name__ == "__main__":
    main()