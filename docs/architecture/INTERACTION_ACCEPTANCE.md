# 交互重构交付记录

两道题使用临时目录中的合成 EEG，经聊天挂载、登记任务、提交人工决定和调用本地命令完成。每个计算步骤读取实际 EEG 产物。真实数据的科学结果、真人操作和云模型自由对话不在此次自动化验收中。

## 文件清单

路径以仓库根目录为起点。源码文件位于 `eeg_harness/` 下。

| 批次 | 文件 | 改动 |
|---|---|---|
| 契约 | `docs/architecture/COMMANDS.md` | 记载 11 个命令的参数、幂等键及签核边界。 |
| 契约 | `docs/architecture/EVENTS.md` | 记载快照、追加事件、投影恢复和决策身份。 |
| 契约 | `docs/architecture/SEAMS.md` | 记载 8 个模型工具的输入、输出、错误及处理方式。 |
| A | `application/sessions.py` | 保留旧快照读取，增加事件日志、卡片、命令回执、焦点及待接受的视图建议。 |
| A | `application/commands.py` | 提供面向调用方的统一命令入口。 |
| A / C | `pipeline/runner.py` | 将审签绑定到 ICA 拟合和试次身份，恢复旧索引，记录实际参数与运行版本。 |
| B | `intake/profiler.py` | 统计每份记录的通道角色、事件计数、记账码候选及声明偏差，投影时替换自由文本。 |
| B | `core/study.py` | 在原 StudyStore 内存储任务级码表、输入指纹和可选分支。 |
| B / C | `pipeline/steps.py` | 在参考前处理通道角色，从冻结净波切出多个分段，记录阈值建议和自定义指标窗。 |
| C | `agent/orchestrator.py` | 接入聊天挂载、模型工具、任务声明及参数透传，修复追加时频分析的频点参数。 |
| C | `desktop/chat_timeline.py` | 展示带成分勾选、坏段采纳和审签状态的卡片。 |
| C | `desktop/app.py` | 接入画布焦点、切换提示条和工作台审签回写。 |
| C | `measures/mi.py` | 输出 C3、C4 各自的 mu ERD 与 beta ERS，并检查用户指定的计算窗。 |
| C | `stats/cluster_perm.py` | 增加单被试跨试次置换，使用校正后的簇概率标记结果。 |
| C | `export/dl.py` | 从签核过的分支固定输入、对齐通道和标签，使用现有 GroupKFold 导出。 |
| C | `export/tables.py` | 生成长表、组表、波形图、地形图与 Word，签发时验证草稿和研究输入。 |
| C | `cli.py` | 提供命令分派、批量净波、分支张量、研究报告及按卡片编号签发的入口。 |
| C | `i18n/locales/zh-CN.json` | 登记新增的中文界面文案。 |
| C | `i18n/locales/en.json` | 为新增文案提供英文翻译。 |
| C | `config/presets/study_template_motor.json` | 给出运动想象参数和可检查的验收条件。 |
| 验证 | `tests/test_interaction_contracts.py` | 验证老快照、事件回放、幂等、隐私、输入换版、焦点、ICA 失效及两道合成题。 |
| 交付 | `docs/architecture/INTERACTION_ACCEPTANCE.md` | 列出改动文件、验收依据和仍需人工决定的事项。 |

## 场景对照

| 场景 | 改前 | 改后 | 依据 |
|---|---|---|---|
| 在聊天中粘贴目录 | 需要先选数据 | 直接体检，首次挂载产生零个任务 | `test_private_intake_projection`、两道合成题的 `setup_study` |
| 一份净波切两套时间窗 | 单个任务只保留一套分段 | 同一净波保留两个分支，主分支仍可用旧地址读取 | `test_motor_contract` |
| 5 人各做 2 个任务 | 逐记录计数容易得到 10 人 | 两个任务分别解释相同事件码，组表按 5 人计算 | `test_dual_task_contract` |
| ICA 卡内勾选并继续 | 要去弹窗操作 | 卡内列出疑似成分及依据，可展开其余成分，确认后续跑 | `decision_card`、`MainWindow.submit_inline_review`、合成题的 `process` |
| 追加 TFR | 缺 `freqs` 时报错 | 显式传频点，落盘特征与指标 | `test_motor_contract` |
| 工作台签核后聊天卡片 | 待审卡可能滞留 | 共用 `review.submit`，把同一卡片改为 `acted` 并保存回执 | `MainWindow._review_jobs`、`submit_gate`、`CommandRegistry._review` |
| M1/M2 进平均参考 | 可能参与均值 | 排除乳突和辅助导，测试逐采样点检查剩余 60 导均值 | `step_preprocess`、`test_motor_contract` |
| 分电极 ERD/ERS | 只有合计指标 | 同时保留旧指标和 C3、C4 各自的百分数 | `measures/mi.py`、`test_motor_contract` |
| 批量净波和分支张量 | 缺对应交付入口 | 导出 5 份净波、SHA-256 清单和两套张量，每折按被试核对训练集与测试集无交集 | `test_motor_contract` |

## 结果解释与人工决定

- 运动想象题验证两份张量形状分别为 `(20, 60, 1126)`、`(20, 60, 1376)`，还逐份比较了原始文件哈希。样本点数包含分段窗口两端。
- 双任务题验证 5 名被试、10 份有效记录、缺伴随文件隔离、码集漂移、坏段只标记以及旧索引与 UID 的兼容。每个被试任务组合导出三幅图，各有 PNG 和 SVG。组表、单人探索性置换、Word 草稿和签发副本均由真实算子生成。
- 用户在入场时决定事件含义，在统计闸门确认条件顺序和指标时间窗。运动想象示例按“功率下降时 ERD 为正”计算。组置换沿用已有算子的最低三人要求；仅有一至两人时各自出探索性图。
- 进程在非审签命令产生副作用后被强杀时，重试同一键会提示核对已有产物。代码保留了按产物回执自动恢复这类命令的 TODO。
- 可选 AutoReject 依赖缺失时相应测试跳过。整套自动化依照指定过滤条件排除 splitter 测试。合成题通过本地结构化命令模拟用户选择，云端模型的一段话答题和真人窗口操作仍未经验证。

## 最终自动化输出

```text
python -m pytest -q -k "not test_workbench_splitters_remain_visible_and_resizable"
302 passed, 1 skipped, 1 deselected, 67 warnings in 272.41s (0:04:32)

python tools/check_i18n.py --strict
source strings : 2899
zh-CN entries  : 2910 (missing 0, orphan 11)
en coverage    : 2899/2899 (100%)
OK
```

测试使用项目指定的解释器和无头 Qt。翻译检查另列出 11 个已无源码引用的旧键。一次较早的四进程冷启动回归在原有 Windows 文件锁初始化时出现 `PermissionError`，最终全量运行通过。没有独立留存 A、B 两批各自通过的完整日志。
