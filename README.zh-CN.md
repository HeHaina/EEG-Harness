# EEG-Harness

[English](README.md) | 简体中文

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
[![Release v0.1.0-beta](https://img.shields.io/badge/Release-v0.1.0--beta-orange.svg)](https://github.com/HeHaina/EEG-Harness/releases/tag/v0.1.0-beta)
![Offline-First](https://img.shields.io/badge/Mode-Offline--First-2F6F6D.svg)
![UI: en / zh-CN](https://img.shields.io/badge/UI-en%20%7C%20zh--CN-555555.svg)

**EEG-Harness** 是一个面向脑电技师、临床研究者和多中心实验室的**本地优先桌面脑电/ERP 工作站**。

它按“可靠的实验室仪器”而不是“黑盒批处理脚本”的方式设计：原始数据严格只读、鼠标交互读图与 ICA 审签直接流畅、自动化预处理在关键人工节点主动暂停等待确认，每一张图、表、报告和复现包都能回溯到原始输入与人工决定。

EEG-Harness **完全离线可独立运行**，不依赖大模型也能完成全流程手动操作。信号处理与统计计算由确定性科学计算库完成；可选接入的大语言模型仅用于自然语言编排和生成可审查的执行计划，不会接触原始患者波形。

> **使用范围声明：** EEG-Harness（`v0.1.0-beta`）面向科研工作流与技师质控辅助，不是医疗器械，不用于临床诊断。

| 深色模式 64 导真实人类脑电工作台 | 端到端对话：一句话需求 → 内联 ERP 结果 |
| :---: | :---: |
| ![EEG-Harness 深色模式 64 导连续波形工作台](docs/assets/08-dark-mode-real-waveform.png) | ![EEG-Harness 对话已完成任务卡片与内联 ERP](docs/assets/01c-chat-completed-erp.png) |
| **对话：跨轮已定约束 + 结构化追问卡** | **对话：ICA 人工审签节点实时暂停与地形图** |
| ![EEG-Harness 对话结构化追问与约束卡片](docs/assets/01a-chat-ask-constraints.png) | ![EEG-Harness 对话内 ICA 审签暂停与实时地形图](docs/assets/01b-chat-ica-gate.png) |
| **对话：五被试队列问答与组水平 ERP** | **交付中心：Word 报告草稿与 6 类导出通道** |
| ![EEG-Harness 对话队列问答与组平均 ERP](docs/assets/01d-chat-cohort-qa.png) | ![EEG-Harness 交付与导出中心预览](docs/assets/07-delivery-real-report.png) |

---

## 一眼看懂 EEG-Harness 的能力

| 能力域 | 核心功能 |
| :--- | :--- |
| **数据接入与多格式兼容** | `.edf`、`.bdf`、`.vhdr/.eeg/.vmrk`、`.set/.fdt`、`.cdt/.ceo/.dpa`、`.cnt`、`.fif`、Compumedics `.slp`、Nihon Kohden `.eeg/.21E`；入场 `SHA-256` 只读溯源，自动检查导联 / 事件 / 采样率 |
| **交互式手动工作台（无需模型）** | 多导连续浏览、阶段对比（`raw` / `filtered` / `clean` / `overlay`）、交互式 ICA 三联审签（头皮地形图 + 激活波形 + PSD + 剔除前后预览）、分段质控与一键分支对比 |
| **可选对话调度（V3 运行时）** | 多轮规划与持久化约束账本（继承 / 覆盖 / 撤销）、结构化追问卡（`AskDecisionCard`）、显式人工审签闸门、最小代价局部返工及原始波形隐私隔离 |
| **分析与统计** | ERP（含不丢试次的 `trimmed_mean` 与 `kde` 稳健聚合）、频谱 PSD / 频段功率 / 熵值、时频（TFR）、功能连接性（`coherence`、`wPLI`）、运动想象、宽表统计与同名异窗防护（默认阻断 vs. 授权个体化） |
| **6 类平级可复现交付** | 可编辑占位符 Word `.docx` 草稿、300 DPI / 矢量 `.png/.svg/.pdf` 插图、`.csv` / 可选 SPSS `.sav` 统计表、标准化 `.fif` 数据、深度学习 `(X, y)` 张量包及无患者数据的 `reproduce.py` MNE 复现包 |
| **本地队列库与可扩展性** | 多批次登记、去重与分拣（`03 数据库`）、本地协议 / Skill / 插件、无头 `eeg-harness-cli` 及版本锁定的 `eeg-harness-mcp` |

---

## 真实人类脑电桌面端操作全流程

以下截图全部来自**真实运行的 Windows 桌面软件**（`eeg-harness-desktop`），处理的均为**同行评审的公开真实人类脑电数据集**（零合成噪声、零效果图、零私有临床患者数据）：

- **PhysioNet `eegmmidb`（`ODC-By 1.0`）**：`S001R04.edf`、`S001R06.edf`（64 导、160 Hz、运动想象）
- **ERP CORE P3（`CC BY 4.0`，Kappenman et al., 2021）**：5 名真实被试视觉 Oddball 队列（947 个有效试次，含连续信号 / ICA / 频谱 / 连接性回放）

### 1. 对话端到端闭环：约束 → 追问卡 → ICA 暂停 → 内联结果（`01 对话`）

- **V3 跨轮结构化约束账本**：通道范围、绘图限制、暂缓导出与审签要求都会显式固定在摘要栏中，配合结构化单选/多选追问卡（见页首中行左侧）在编排前完成确认。
- **对话内人工闸门实时暂停**：运行 `S001R06.edf` 到 `review_ica` 时，直接在对话时间线暂停并内嵌 **5 张实时 64 导 ICA 头皮地形图**与 **Open ICA components review** 按钮（见页首中行右侧）。
- **内联完成结果卡**：`S001R04.edf` 完成后（`10/10 steps · 3 review gates`），直接给出试次保留率（`97%`、`29` 段）与可交互的 `ERP · Fc5.` 波形卡（见页首右上）。
- **队列级问答**：对内置 5 被试 ERP CORE P3 队列直接提问，即时给出定量指标（`Pz` 处 `8.49 µV`）与 `Group ERP (±1 SEM)` 组平均波形（见页首左下）。
- 原始波形始终留在本地，绝不发送给任何大模型。

### 2. 在关键人工节点审查真实生物伪迹（`ICA review`）

系统不会静默删除成分或试次。运行到 `S001R06.edf` 的 `review_ica` 闸门时自动暂停为 **Awaiting review**，打开交互式 **ICA 审签界面**：64 导头皮地形图中 `IC00` 精准捕获了经典的额极眨眼偶极子（对应激活波形 `4.0 s` 处的尖峰，`Suggested: IC00, IC11`），同屏展示 EOG 评分、功率谱密度（PSD, `dB/Hz`）及*剔除前后实时波形对比*，经技师确认后才保存为新版本。

![EEG-Harness 交互式 ICA 人工审签界面（PhysioNet S001R06.edf 真实 64 导脑电），清晰展示额极眨眼伪迹 IC00、EOG 评分、尖峰激活、PSD 与剔除前后对比](docs/assets/03-workbench-real-ica.png)

### 3. 多阶段连续真实脑电流畅浏览（`Waveforms`）

审签通过后，在专注画布模式下浏览 64 导连续脑电（`clean_raw.fif`，每屏 12 导、带 `T0` / `T2` 触发标记与 `158 µV` 幅值定标尺）。可在 `Input raw`、`Filtered raw`、`Clean raw`、`Reviewed epochs` 之间一键切换或开启 `Overlay versions` 叠图对比，原文件全程 SHA-256 锁定只读。

![EEG-Harness 浅色模式连续波形浏览界面（PhysioNet S001R04.edf 真实 64 导脑电），含完整多阶段切换条与事件标记](docs/assets/02-workbench-real-waveform.png)

### 4. 频谱 PSD、五频段功率、熵值与枕叶 Alpha 地形图（`Spectrum & time-frequency`）

切换至 **Statistics → B Spectrum & time-frequency** 查看真实被试（`ERP CORE P3 S01`）的频域特征：`FP1` 功率谱密度（`µV²/Hz`）、`Target` vs. `NonTarget` 五频段能量柱状图、清晰呈现枕叶后部优势的 **Alpha 地形图**，以及 `TBR`、排列熵与样本熵指标表。

![EEG-Harness 频谱分析界面（ERP CORE P3 S01 真实脑电），含 FP1 PSD、频段能量、枕叶 Alpha 头皮地形图与熵值指标](docs/assets/04-workbench-real-spectrum.png)

### 5. 功能连接性矩阵与网络阈值筛选（`Connectivity`）

打开 **Statistics → C Connectivity** 查看 28 导联真实 Alpha 频段相干性（`coherence`）功能连接矩阵，支持交互式边阈值滑块、条件/频段/指标切换，以及一键导出 `PNG / PDF / SVG`。

![EEG-Harness 功能连接性分析界面（ERP CORE P3 S01 真实脑电），展示 28x28 Alpha 相干矩阵与阈值滑块](docs/assets/05-workbench-real-connectivity.png)

### 6. 队列 ERP 组平均对比与分支切换（`A ERP`）

对比 5 名真实被试（`ERP CORE P3`）的组水平 P300 波形（`Target`、`Non-target`、`Target − non-target` 及 `±1 between-subject SEM`），切换 `Arithmetic mean` 或不丢试次的稳健聚合算法（`trimmed_mean`、`kde`），叠加查看 `S01`–`S05` 个体曲线，并将选定视图直接加入**交付篮（Delivery Basket）**。

![EEG-Harness 队列 ERP 视图（ERP CORE P3 五名真实被试），展示 P300 差波、SEM 误差带、被试切换与交付篮计数](docs/assets/06-workbench-real-erp-cohort.png)

### 7. 一站式导出可复现交付物（`交付与导出中心`）

在任意界面点击右上角 **Delivery & Export** 管理交付篮，按 **6 类平级通道**导出：

1. **Word 审签报告（`.docx`）** — 定量表格与勾选插图同可编辑叙事占位符分离，支持 `DRAFT` / `SIGNED` 版本状态。
2. **高清矢量图（`.png` / `.svg` / `.pdf`）** — 与当前极性和分支设置严格一致的出版级插图。
3. **统计表与汇总（`.csv` / 可选 `.sav`）** — 内置**同名异窗防护**：默认策略下跨被试时间窗不一致会阻断组统计；经明确授权的个体化时间窗会在 `long.csv`、`group.csv`、`export_manifest.json` 中完整记录每人的实际 `window_start_ms` / `window_end_ms`。
4. **独立 MNE 复现脚本包（`reproduce.py` ZIP）** — 不含患者数据的复现包，支持校验哈希一致性。
5. **标准化清洗数据（`.fif`）** — 带完整血缘关系的当前阶段信号产物。
6. **深度学习张量包（`(X, y)`）** — 与人工复核分段及元数据对齐的训练张量。

![EEG-Harness 交付与导出中心界面，展示交付篮、内嵌真实 ERP 图的 Word 报告草稿预览与 6 类平级导出标签](docs/assets/07-delivery-real-report.png)

---

## 界面结构与核心保障

左侧导航栏包含 4 个主视图，外加右上角独立的**交付与导出中心**：

1. **`01 对话`** — 真实用户会话、ERP CORE P3 基准首页、自然语言任务栏（支持本地 Ollama/OpenAI 兼容端点或外部 API）及 V3 跨轮约束账本。
2. **`02 工作台`** — 覆盖 `入场体检`、`ICA 审签`、`分段质控`、`波形浏览` 与 `统计分析`（ERP、PSD/时频、连接性、DL 张量、组统计审查），支持一键深浅色切换（见页首深色 64 导波形监视器）。
3. **`03 数据库`** — 多批次数据登记、去重、血缘追溯与分拣队列管理。
4. **`04 设置`** — 四套外观预设（暖纸 / 经典 / 石墨 / 海盐，深浅色模式与缩放）、独立的界面与报告语言（`en` / `zh-CN`）、模型接入配置与本地插件管理。

---

## 安装与启动

需要 **Python 3.10+**（桌面端已在 Python 3.12 + PySide6 6.9.1 下验证）。

### 桌面端安装（推荐）

```sh
python -m pip install -e ".[desktop]"
eeg-harness-desktop
```

Windows 下安装依赖后，也可直接双击仓库根目录的 `Start-EEG-Harness.bat` 启动桌面工作站。

可选扩展（SPSS `.sav` 导出、ICLabel 建议、AutoReject 对照与开发测试）：

```sh
python -m pip install -e ".[desktop,spss,iclabel,autoreject,dev]"
```

无头 CLI（与桌面端共享同一套工作区与会话账本）：

```sh
eeg-harness-cli --help
# 或: python -m eeg_harness.cli --help
```

### 离线 / 医院内网安装

```sh
python -m pip download --dest wheelhouse ".[desktop]" "setuptools>=77" "packaging>=24.2"
python -m pip install --no-index --find-links wheelhouse ".[desktop]"
python -m eeg_harness.desktop
```

可通过环境变量 `EEG_HARNESS_HOME` 指定工作区、账本和报告草稿存放目录。

---

## 快速体验与可复现基准

```sh
python demo/make_demo_data.py
python demo/run_demo.py
python -m pytest -q
python tools/check_i18n.py --strict
```

公开基准脚本位于 `benchmarks/`（仓库不包含连续人类脑电原文件；`eeg_harness/resources/erp_core_p3/` 仅内置 CC BY 4.0 衍生 ERP 摘要）：

- `python benchmarks/run_planner_eval.py --backend rules --lang both` — 中英双语确定性计划编译评测
- `python -m benchmarks.verify_public --cache runs/public-cache --download --output runs/public-verification.json` — 公开数据集只读追溯核验（PhysioNet `eegmmidb` / OpenNeuro `ds003061`）
- `python -m benchmarks.erp_core_p3 trials --data-root <ERP_CORE_RAW_DIR> --epoch-root <ERP_CORE_EPOCH_DIR>` — ERP CORE P3 差波与稳健聚合复核

预计算的脱敏基准结果见 [`benchmarks/results/erp_core_p3_summary.json`](benchmarks/results/erp_core_p3_summary.json)。

---

## 路线图

- **第一阶段 — EEG / ERP 本地工作站**（`v0.1.0-beta`，*当前*）：离线手动工作台、V3 对话约束运行时、本地队列管理与 6 类可复现交付。
- **第二阶段 — 长程睡眠与癫痫读图**（*规划中*）：超长记录与高采样率流畅浏览、导联组合与参考切换、人工睡眠分期与异常波形标记。
- **第三阶段 — 算子、插件与 Skill 生态**（*规划中*）：算子 SDK、插件兼容性与参数契约、外部算法接入与可视化工作流图。
- **第四阶段 — 专用本地脑电小模型**（*规划中*）：基于核验轨迹微调的离线领域模型，在本地承担需求澄清、算子调度与最小代价返工。

---

## 开源许可

本项目采用 [Apache License 2.0](LICENSE) 开源。范围声明、第三方依赖许可、LGPL 动态库说明及公开数据集引用见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
