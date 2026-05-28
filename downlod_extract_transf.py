"""
L64 SP3 一体化处理脚本。

仅保留四个可配置参数：
- resource-url: 信息源根地址
- parent-dir: 输出父目录
- start: 开始日期
- end: 结束日期

输出目录树固定为：
parent-dir/
  gz/
  sp3/
  transf_csv/
  <parent-dir-name>.parquet

依赖：
    pandas, tqdm, decay_analyzer
"""

from __future__ import annotations

import argparse
import gzip
import html.parser
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from tqdm import tqdm

from decay_analyzer.data.sp3_gcrf import process_sp3_to_gcrf_csv


DEFAULT_RESOURCE_URL = "https://isdc-data.gfz.de/orbit/L64/RSO/"
DEFAULT_PARENT_DIR = "GRACE-FO_2024"
DEFAULT_YEAR = 2024
DEFAULT_START = "2024-04-10"
DEFAULT_END = "2024-06-10"


class LinkParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value)


def parse_date(value: str) -> date:
    s = value.strip()
    # 允许多种分隔符（- . /）并接受单数字的月/日
    s = re.sub(r"[./]", "-", s)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if not m:
        raise ValueError(f"无效的日期格式: {value!r}；期望 YYYY-MM-DD（可使用 - . / 作为分隔符）")
    y, mo, da = m.groups()
    return date(int(y), int(mo), int(da))


def iter_dates(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def fetch_links(url: str) -> list[str]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        html_text = response.read().decode("utf-8", errors="ignore")

    parser = LinkParser()
    parser.feed(html_text)
    return parser.links


def download_sp3_files(resource_url: str, start: date, end: date, output_root: Path) -> None:
    if start > end:
        raise ValueError("start 不能晚于 end")

    ensure_directory(output_root)
    print(f"输入信息源: {resource_url}")
    print(f"输出目录: {output_root}")
    print(f"时间范围: {start:%Y-%m-%d} -> {end:%Y-%m-%d}")

    for current in iter_dates(start, end):
        year = current.year
        doy = f"{current.timetuple().tm_yday:03d}"
        folder_url = f"{resource_url}{year}/{doy}/"
        local_folder = output_root / str(year) / doy
        ensure_directory(local_folder)

        print(f"正在处理: {folder_url}")
        try:
            links = fetch_links(folder_url)
        except urllib.error.URLError as exc:
            print(f"  读取目录失败: {exc}")
            continue

        sp3_links = [link for link in links if link.endswith(".sp3.gz")]
        if not sp3_links:
            print("  未找到 .sp3.gz 文件")
            continue

        for link in sp3_links:
            file_url = urllib.parse.urljoin(folder_url, link)
            local_path = local_folder / Path(link).name
            if local_path.exists():
                print(f"  文件 {local_path.name} 已存在，跳过")
                continue

            print(f"  正在下载: {local_path.name}")
            try:
                with urllib.request.urlopen(file_url) as response, open(local_path, "wb") as out_file:
                    shutil.copyfileobj(response, out_file)
            except urllib.error.URLError as exc:
                print(f"  下载失败: {file_url} -> {exc}")


def extract_gz_files(input_root: Path, output_root: Path) -> None:
    if not input_root.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_root}")

    ensure_directory(output_root)
    gz_files = sorted(input_root.rglob("*.sp3.gz"))

    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_root}")
    print(f"找到 {len(gz_files)} 个压缩文件")

    if not gz_files:
        return

    for gz_file in gz_files:
        relative_path = gz_file.relative_to(input_root)
        target_path = (output_root / relative_path).with_suffix("")
        ensure_directory(target_path.parent)

        if target_path.exists():
            print(f"跳过（已存在）: {target_path}")
            continue

        print(f"正在解压: {gz_file}")
        try:
            with gzip.open(gz_file, "rb") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  成功解压到: {target_path}")
        except OSError as exc:
            print(f"  解压失败: {gz_file} -> {exc}")


def infer_year_doy(sp3_path: Path, root_dir: Path, default_year: int) -> tuple[int, Optional[int]]:
    parts = sp3_path.relative_to(root_dir).parts
    if len(parts) >= 2 and re.fullmatch(r"\d{4}", parts[0]) and re.fullmatch(r"\d{3}", parts[1]):
        return int(parts[0]), int(parts[1])
    if len(parts) >= 1 and re.fullmatch(r"\d{3}", parts[0]):
        return default_year, int(parts[0])
    return default_year, None


def process_one_sp3(sp3_path: Path, root_dir: Path, csv_dir: Optional[Path], default_year: int) -> Optional[pd.DataFrame]:
    try:
        if csv_dir is not None:
            relative_path = sp3_path.relative_to(root_dir)
            csv_path = (csv_dir / relative_path).with_suffix(".csv")
            ensure_directory(csv_path.parent)
            result_csv = process_sp3_to_gcrf_csv(str(sp3_path), output_csv_path=str(csv_path))
        else:
            result_csv = process_sp3_to_gcrf_csv(str(sp3_path))

        df = pd.read_csv(result_csv)

        year, doy = infer_year_doy(sp3_path, root_dir, default_year)
        if doy is not None:
            df["year"] = year
            df["doy"] = doy
            df["date"] = pd.to_datetime(f"{year}-{doy}", format="%Y-%j")

        df["sp3_file"] = sp3_path.name
        return df
    except Exception as exc:
        tqdm.write(f"处理失败: {sp3_path} -> {exc}")
        return None


def convert_sp3_files(input_root: Path, csv_output_dir: Path, output_path: Path, year: int) -> None:
    if not input_root.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_root}")

    sp3_files = sorted(input_root.rglob("*.sp3"))
    print(f"输入目录: {input_root}")
    print(f"找到 {len(sp3_files)} 个 SP3 文件")
    print(f"中间 CSV 目录: {csv_output_dir}")
    print(f"输出文件: {output_path}")

    if not sp3_files:
        return

    ensure_directory(csv_output_dir)

    all_dfs: list[pd.DataFrame] = []
    for sp3_file in tqdm(sp3_files, desc="处理 SP3 文件", unit="file"):
        relative_path = sp3_file.relative_to(input_root)
        csv_path = (csv_output_dir / relative_path).with_suffix(".csv")
        ensure_directory(csv_path.parent)
        try:
            result_csv = process_sp3_to_gcrf_csv(str(sp3_file), output_csv_path=str(csv_path))
            df = pd.read_csv(result_csv)
            year_value, doy = infer_year_doy(sp3_file, input_root, year)
            if doy is not None:
                df["year"] = year_value
                df["doy"] = doy
                df["date"] = pd.to_datetime(f"{year_value}-{doy}", format="%Y-%j")
            df["sp3_file"] = sp3_file.name
            all_dfs.append(df)
        except Exception as exc:
            tqdm.write(f"处理失败: {sp3_file} -> {exc}")

    if not all_dfs:
        print("没有成功处理的数据")
        return

    merged_df = pd.concat(all_dfs, ignore_index=True)
    for col in ["UTC", "datetime", "time", "Timestamp"]:
        if col in merged_df.columns:
            merged_df[col] = pd.to_datetime(merged_df[col])
            merged_df.sort_values(col, inplace=True)
            break

    ensure_directory(output_path.parent)
    if output_path.suffix.lower() == ".parquet":
        merged_df.to_parquet(output_path, index=False)
    else:
        merged_df.to_csv(output_path, index=False)

    print(f"合并数据已保存至: {output_path}")
    print(f"总行数: {len(merged_df)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="L64 SP3 下载、解压、转换工具")
    parser.add_argument("--resource-url", "--resouce-url", dest="resource_url", default=DEFAULT_RESOURCE_URL, help="信息源根地址")
    parser.add_argument("--parent-dir", default=DEFAULT_PARENT_DIR, help="父目录，输出树将生成在此目录下")
    parser.add_argument("--start", default=DEFAULT_START, help="开始日期，格式 YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END, help="结束日期，格式 YYYY-MM-DD")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    resource_url = args.resource_url
    parent_dir = Path(args.parent_dir)
    parent_name = parent_dir.name

    download_root = parent_dir / "gz"
    extract_root = parent_dir / "sp3"
    csv_root = parent_dir / "transf_csv"
    output_path = parent_dir / f"{parent_name}.parquet"

    download_sp3_files(
        resource_url=resource_url,
        start=parse_date(args.start),
        end=parse_date(args.end),
        output_root=download_root,
    )

    extract_gz_files(download_root, extract_root)
    convert_sp3_files(extract_root, csv_root, output_path, DEFAULT_YEAR)


if __name__ == "__main__":
    main()