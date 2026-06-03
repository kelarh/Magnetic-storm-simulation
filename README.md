# 卫星数据处理与分析（CHAMP / GRACE-FO 系列）

本仓库包含用于处理 CHAMP (2003) 与 GRACE-FO (2024) 数据的脚本：从原始压缩数据解包、转换为 CSV、到滑窗衰减分析与 KP 率相关绘图。

## 目录概览

- ✨ **数据目录**: CHAMP_2003/、GRACE-FO_2024/ —— 原始 gz、SP3 与转换后的 CSV 结果。
- 🧰 **脚本**:
  - [batch_transf_csv.py](batch_transf_csv.py#L1) — 批量解压、转换并输出 CSV（按轨周/日组织）。
  - [sliding_window_decay_analysis.py](sliding_window_decay_analysis.py#L1) — 基于滑动窗口的衰减/衰落率分析。
  - [kp_rate_a/plot_kp_decay_scatter.py](kp_rate_a/plot_kp_decay_scatter.py#L1) — 绘制 KP 率相关的散点图与对比图。
  - 其它工具与模块位于 `src/` 子目录，可按需引用。

## 环境与依赖
推荐使用 Conda 环境（仓库含 `environment.yml`）：

```bash
conda env create -f environment.yml
conda activate orekit
```

如果你更倾向于 pip，也可在激活环境后自行安装所需包。

（注意：本仓库的部分脚本可能假定环境名或已安装的包；如果遇到 import 错误，请查看或更新 [environment.yml](environment.yml#L1)）

## 快速开始

1. 准备数据
  - 将原始 gz 和 sp3 文件放在对应目录：例如 `CHAMP_2003/gz/2003/` 与 `CHAMP_2003/sp3/2003/`。

2. 生成或刷新 CSV（示例）

```bash
python batch_transf_csv.py
# 该脚本会读取仓库内的原始数据目录并把转换后的 CSV 写入 transf_csv/...
```

3. 运行滑动窗口分析

```bash
python sliding_window_decay_analysis.py
# 输出示例位于各自的 result/ 子目录
```

4. 生成 KP 相关图表

```bash
python kp_rate_a/plot_kp_decay_scatter.py
# 脚本会读取 OMNI 与卫星结果 CSV，绘制散点图并保存到 kp_rate_a/result/（如存在）
```

如果某些脚本需要命令行参数或配置文件，请在脚本顶部查看注释或直接打开对应文件阅读使用说明。

## 常见文件与输出说明
- `transf_csv/`：由 `batch_transf_csv.py` 生成的中间/最终 CSV 文件，按年份/周组织。
- `CHAMP_2003/result/` 与 `GRACE-FO_2024/result/`：汇总结果与过滤后的 CSV（例如 `sg_filter.csv`）。
- `kp_rate_a/result/`：绘图脚本的输出（若存在）。

## 贡献与问题
欢迎提交 issue 或 PR 来改进脚本、补充示例或改善数据处理流程。请在提交时说明数据来源与复现步骤。

## 联系
如需帮助或希望我为某个脚本补充更详细的使用示例，发起会话并告诉我你想要运行的脚本与数据样例。

## 许可证

本项目采用 MIT 许可证，详见仓库根目录的 `LICENSE` 文件。

权限说明：允许在满足 MIT 许可条款的情况下复制、修改、分发和商业使用本软件。若需更改版权声明，请编辑 `LICENSE` 文件顶部的版权声明行。
