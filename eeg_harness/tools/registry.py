# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""工具注册表：声明式工具契约（01_开发规格.md §7）。

每个工具声明：名称/版本、输入 schema（参数名→类型）、必需前置产物、可用模式、
摘要（中文动作名）、实现路径、是否可安全重试。执行仍经由 Runner 步骤或
适配器函数；本模块负责注册、校验与可用性查询，不做任意 Python 执行。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..i18n import N_, catalog, get_lang, msg_key, tr

USER_DISABLED = "disabled_by_user"

_TOOL_KINDS = {"check", "process", "review", "stats", "plot", "report"}


@dataclass
class ToolSpec:
    name: str
    version: str
    kind: str                       # check|process|review|stats|plot|report
    summary_zh: str                 # 中文动作名（计划/摘要显示用）
    params: dict[str, type] = field(default_factory=dict)          # 必需参数
    optional_params: dict[str, type] = field(default_factory=dict)
    requires: list[str] = field(default_factory=list)              # 前置产物 kind
    produces: list[str] = field(default_factory=list)              # 产物 kind
    modes: tuple[str, ...] = ("auto", "semi_auto", "manual")
    retry_safe: bool = True
    impl_path: str = ""             # 实现位置（可读，审计用）
    step: str | None = None         # 对应 Runner STEP_REGISTRY 步骤名
    handler: Callable | None = None  # 非步骤工具的直调实现
    unavailable_reason: str = ""    # 非空 = 依赖缺失，工具不可用（E12）

    json_schema: dict = field(default_factory=dict)
    consumes: list[str] | None = None
    mandatory_gate: str | None = None
    invalidation_tier: str = "L1"

    def __post_init__(self):
        if self.consumes is None:
            self.consumes = self.requires.copy()
        if not self.json_schema:
            types = {str:"string", dict:"object", list:"array", float:"number", int:"integer", bool:"boolean"}
            props = {k:{"type":types[v]} for k,v in (self.params | self.optional_params).items()}
            self.json_schema = dict(type="object", properties=props, required=list(self.params), additionalProperties=False)

    def contract(self):
        return dict(name=self.name, category=self.kind, description=self.summary_zh, parameters=self.json_schema,
                    consumes=self.consumes, produces=self.produces, mandatory_gate=self.mandatory_gate,
                    invalidation_tier=self.invalidation_tier)

    @property
    def summary(self) -> str:
        """Display name in the current interface language."""
        return tr(self.summary_zh)  # i18n: dynamic

    def validate(self, params: dict[str, Any]) -> list[str]:
        errs = []
        for k, typ in self.params.items():
            if k not in params:
                errs.append(tr("缺少参数 {name}", name=k))
            elif not isinstance(params[k], typ) or isinstance(params[k], bool) and typ is not int:
                errs.append(tr("参数 {name} 类型应为 {type}", name=k, type=typ.__name__))
        for k, typ in self.optional_params.items():
            if k in params and not isinstance(params[k], typ):
                errs.append(tr("参数 {name} 类型应为 {type}", name=k, type=typ.__name__))
        return errs


REGISTRY: dict[str, ToolSpec] = {}

def control_contracts():
    """Explicit MCP allowlist. Never derive external access from REGISTRY."""
    from ..control.contracts import TOOLS
    from copy import deepcopy
    return deepcopy(TOOLS)


def register(spec: ToolSpec) -> None:
    REGISTRY[spec.name] = spec


def get(name: str) -> ToolSpec:
    if name not in REGISTRY:
        raise KeyError(tr("未注册工具：{name}", name=name))
    return REGISTRY[name]


def available_tools() -> list[ToolSpec]:
    """E12：依赖缺失的工具不出现在可执行列表（已有结果仍可查看）。"""
    return [s for s in REGISTRY.values() if not s.unavailable_reason]


def localized_unavailable_reason(reason: str) -> str:
    """Resolve a display reason without changing the stored availability code."""
    if not reason:
        return ""
    if reason == USER_DISABLED:
        return tr("用户在设置中停用")
    key = msg_key(reason)
    if key not in catalog("zh-CN") or (get_lang() != "zh-CN" and key not in catalog(get_lang())):
        return reason
    return tr(reason)  # i18n: dynamic


def check_call(name: str, params: dict[str, Any]) -> list[str]:
    """调用前校验：未知工具/参数缺失/依赖不可用分开报错。"""
    if name not in REGISTRY:
        return [tr("未知工具：{name}", name=name)]
    spec = REGISTRY[name]
    errs = spec.validate(params)
    if spec.unavailable_reason:
        errs.append(tr("工具不可用：{reason}", reason=localized_unavailable_reason(spec.unavailable_reason)))
    return errs


def run_study_tool(studies, name: str, study_id: str, **params):
    """Dispatch local Study tools only. Approval is outside the tool registry."""
    spec = get(name)
    if spec.handler is None:
        raise ValueError(tr("{name} 不是研究统计工具", name=name))
    errors = check_call(name, params)
    if extra := params.keys() - spec.params.keys() - spec.optional_params.keys():
        errors.append(tr("未知参数：{parameters}", parameters=", ".join(sorted(extra))))
    if errors:
        raise ValueError("；".join(errors))
    return spec.handler(studies, study_id, **params)


def _register_study_tools() -> None:
    from ..application import study_stats as svc
    from ..measures import erp
    from ..stats import contrast, design_check, inference, presentation
    from functools import partial
    from ..measures.common import extract_feature
    from ..export.dl import export_dl
    from ..export.tables import export_tables
    from ..export.report import material
    register(ToolSpec("feature_report_material","1.0","report",N_("生成可追溯的研究结果报告选材"),
                      params={"source_id":str},handler=material,impl_path="eeg_harness.export.report.material"))
    from ..measures.tfr import resummarize
    register(ToolSpec("summarize_tfr","1.0","process",N_("从已有时频张量重新选基线或窗口"),
                      params={"table_id":str,"spec":dict},produces=["MT"],handler=resummarize,
                      impl_path="eeg_harness.measures.tfr.resummarize"))

    for name, label in (("tfr",N_("时频功率与 ITPC")), ("spectral",N_("功率谱与熵")),
                        ("connectivity",N_("连接性与图论")), ("mi",N_("运动想象时序与侧化"))):
        register(ToolSpec("extract_"+name,"1.0","process",label,params={"spec":dict},
                          requires=["epochs"],produces=["MT","Tensor"],
                          handler=partial(extract_feature,plugin=name),
                          impl_path=f"eeg_harness.measures.{name}.feature"))
    for name,label,handler,params in (
            ("export_dl",N_("按被试划分深度学习数据"),export_dl,{"spec":dict}),
            ("export_tables",N_("导出指标长表与 SPSS 宽表"),export_tables,{"table_id":str})):
        register(ToolSpec(name,"1.0","process",label,params=params,handler=handler,
                          optional_params={"output_format":str,"name_template":str} if name=="export_tables" else {},
                          impl_path=f"{handler.__module__}.{handler.__name__}"))

    register(ToolSpec("extract_dual_gfp", "1.0", "process", N_("从已固定的 Epochs 提取双 GFP"),
                      optional_params={"channels": list}, requires=["epochs"], produces=["MT", "Tensor"],
                      handler=erp.extract_gfp, impl_path="eeg_harness.measures.erp.extract_gfp"))
    items = [
        ("check_feature_design",N_("复核聚类置换或混合模型设计"),design_check.check_feature,
         {"table_id":str,"model":str,"spec":dict},{}),
        ("fit_feature_model",N_("执行已批准的聚类置换或混合模型"),design_check.fit_feature,
         {"check_id":str,"review_id":str},{}),
        ("study_overview", N_("条件、试次数与共享导联概览"), svc.overview, {}, {}),
        ("list_measures", N_("查询已保存的测量定义"), svc.list_measures, {}, {}),
        ("describe_object", N_("查询统计对象摘要"), svc.describe_object, {"object_id": str}, {}),
        ("submit_stats_request", N_("校验统计请求草稿"), svc.submit_request, {"request": dict}, {}),
        ("extract_measures", N_("按指定规格提取 ERP 指标"), erp.extract, {"measure_id": str}, {}),
        ("compute_contrast", N_("按条件权重计算被试对比"), contrast.compute,
         {"table_id": str, "contrast_spec_id": str}, {}),
        ("check_design", N_("核对被试、排除条件和校正家族"), design_check.check,
         {"contrast_id": str}, {"inference_id": str}),
        ("run_inference", N_("使用已确认的统计设计执行推断"), inference.fit,
         {"check_id": str, "review_id": str}, {}),
        ("run_anova", N_("使用已确认的 RM-ANOVA 设计执行推断"), svc.run_anova,
         {"metric_table_id": str, "design": dict, "review_id": str}, {}),
        ("exploratory_pointwise", N_("执行未校正的探索性逐点检验"), presentation.exploratory,
         {"contrast_id": str}, {"alpha": float}),
        ("plot_study_contrast", N_("绘制研究对比波形"), presentation.plot,
         {"contrast_id": str}, {"exploratory_id": str}),
    ]
    for name, label, handler, required, optional in items:
        register(ToolSpec(name, "1.0", "stats", label, params=required, optional_params=optional,
                          handler=handler, impl_path=f"{handler.__module__}.{handler.__name__}",
                          step=None))


def _register_defaults() -> None:
    from ..pipeline import steps as _steps  # noqa: F401（确认步骤模块可导入）
    register(ToolSpec("inspect_input", "1.0", "check", N_("检查事件源、通道和条件映射"),
                      optional_params={"source": str, "conditions": dict},
                      produces=["event_evidence"], step="inspect_input",
                      impl_path="eeg_harness.pipeline.steps.step_intake"))
    register(ToolSpec("describe_contrast", "1.0", "process", N_("计算两个已确认条件的描述性 ERP 差异"),
                      params={"conditions": list}, optional_params={"channel": str, "window_ms": list},
                      requires=["epochs"], produces=["table", "figure"], step="describe_contrast",
                      impl_path="eeg_harness.pipeline.steps.step_describe_contrast"))
    register(ToolSpec("inference_pending", "1.0", "stats", N_("推断依据不足时转人工确认分析单位与校正方案"),
                      produces=[], step="inference_pending",
                      impl_path="eeg_harness.pipeline.steps.step_inference_pending"))
    register(ToolSpec("inspect_wide_stats", "1.0", "stats", N_("核对宽表输入、列字典与统计选项"),
                      params={"request": dict}, produces=["wide_design"],
                      step="inspect_wide_stats",
                      impl_path="eeg_harness.pipeline.steps.step_inspect_wide_stats"))
    register(ToolSpec("wide_table_audit", "1.0", "stats", N_("按已核准的宽表配置执行统计并出结果表"),
                      produces=["table", "figure"], step="wide_table_audit",
                      impl_path="eeg_harness.pipeline.steps.step_wide_table_audit",
                      retry_safe=False))
    register(ToolSpec("import_review_epochs", "1.0", "process",
                      N_("导入 SET 或 FIF 格式的旧版分段作为可复核的基础分段"),
                      produces=["epochs"], step="import_review_epochs",
                      impl_path="eeg_harness.pipeline.paradigms.import_epochs"))
    register(ToolSpec("paradigm_features", "1.0", "process",
                      N_("从已复核分段提取 MI/频谱/连接特征并按范式检验"),
                      requires=["epochs"], produces=["table", "figure"],
                      step="paradigm_features",
                      impl_path="eeg_harness.pipeline.paradigms.features"))

    register(ToolSpec(
        name="check_data", version="1.0", kind="check",
        summary_zh=N_("检查数据（通道/采样率/事件）"),
        params={"input_root": str},
        produces=["input_manifest"], impl_path="eeg_harness.pipeline.steps.step_discover",
        step="discover_records"))
    register(ToolSpec(
        name="inspect_events", version="1.0", kind="check",
        summary_zh=N_("检查通道、采样率与事件"),
        produces=[], step="inspect_events",
        impl_path="eeg_harness.pipeline.steps.step_inspect"))
    register(ToolSpec(
        name="parse_config", version="1.0", kind="check",
        summary_zh=N_("解析配置（来源与本次覆盖）"),
        params={"config_ref": str}, optional_params={"overrides": dict},
        produces=[], impl_path="eeg_harness.config.resolver", step=None))
    register(ToolSpec(
        name="preprocess", version="1.0", kind="process",
        summary_zh=N_("预处理（滤波/重参考/降采样）"),
        produces=["raw"], invalidation_tier="L4", step="preprocess", impl_path="eeg_harness.pipeline.steps.step_preprocess"))
    register(ToolSpec(
        name="refilter_raw", version="1.0", kind="process",
        summary_zh=N_("在连续 Raw 上为下游分支二次滤波"),
        requires=["raw"], produces=["raw"], step="refilter_raw",
        impl_path="eeg_harness.pipeline.steps.step_refilter"))
    register(ToolSpec(
        name="build_resting_epochs", version="1.0", kind="process",
        summary_zh=N_("连续静息态数据滑窗分段（跳过 BAD/EDGE）"),
        requires=["raw"], produces=["epochs"], mandatory_gate="review_epochs", invalidation_tier="L2", step="build_resting_epochs",
        impl_path="eeg_harness.pipeline.resting.build_sliding_epochs"))
    register(ToolSpec(
        name="profile_input", version="1.0", kind="check",
        summary_zh=N_("对单条异构记录做深体检并生成结构指纹"),
        params={"path": str}, optional_params={"sample_seconds": float},
        produces=["intake_profile"], impl_path="eeg_harness.intake.profiler.profile_file"))
    register(ToolSpec(
        name="cluster_input_schemas", version="1.0", kind="check",
        summary_zh=N_("按通道/采样率/事件结构聚成可复用簇"),
        params={"profiles": list}, produces=["schema_clusters"],
        impl_path="eeg_harness.intake.cluster.cluster_profiles"))
    register(ToolSpec(
        name="apply_intake_rule", version="1.0", kind="process",
        summary_zh=N_("校验并批量应用已确认的入库规则"),
        params={"profile": dict, "rule": dict}, produces=["intake_result"],
        impl_path="eeg_harness.intake.rules.apply_rule"))
    register(ToolSpec(
        name="get_waveform_tile", version="1.0", kind="check",
        summary_zh=N_("按需读取带滤波保护边界的波形切片"),
        params={"source": str, "channels": list, "t0": float, "t1": float},
        optional_params={"target_fs": float, "padding_s": float}, produces=["waveform_tile"],
        impl_path="eeg_harness.io.tile.get_waveform_tile"))
    register(ToolSpec(
        name="pseudonymize_identity", version="1.0", kind="process",
        summary_zh=N_("在本地 Vault 中生成稳定假名"),
        params={"identity": dict}, produces=["pseudo_identity"],
        impl_path="eeg_harness.core.vault.Vault.pseudonymize_identity"))
    register(ToolSpec(
        name="catalog_rebuild", version="1.0", kind="process",
        summary_zh=N_("从 runs 与 studies 目录重建 SQLite 台账"),
        params={"runs_root": str}, produces=["catalog"],
        impl_path="eeg_harness.core.catalog.Catalog.rebuild"))
    register(ToolSpec(
        name="detect_artifacts", version="1.0", kind="review",
        summary_zh=N_("用选定策略提出坏道/坏 IC/坏试次建议"),
        optional_params={"detector": str, "executable": str}, requires=["raw"],
        produces=["review"], step="detect_artifacts",
        impl_path="eeg_harness.pipeline.steps.step_detect_artifacts", retry_safe=False))
    register(ToolSpec(
        name="aggregate_evoked", version="1.0", kind="process",
        summary_zh=N_("按均值/中位数/截尾均值/KDE 稳健聚合 ERP"),
        optional_params={"aggregator": str, "proportion": float, "bandwidth_quantile": float}, requires=["epochs"],
        produces=["evoked"], step="compute_erp",
        impl_path="eeg_harness.pipeline.strategies.evoked_aggregator"))
    register(ToolSpec(name="preview_wavelet_eog", version="1.0", kind="review",
        summary_zh=N_("生成小波去眼电对照"), requires=["raw"], produces=["figure"],
        step="preview_wavelet_eog", impl_path="eeg_harness.pipeline.steps.step_preview_wavelet_eog"))
    register(ToolSpec(name="apply_wavelet_eog", version="1.0", kind="review",
        summary_zh=N_("执行去眼电复核决定"), requires=["raw", "review"], produces=["raw"],
        step="apply_wavelet_eog", impl_path="eeg_harness.pipeline.steps.step_apply_wavelet_eog", retry_safe=False))
    register(ToolSpec(name="detect_epoch_artifacts",version="1.0",kind="review",
        summary_zh=N_("AutoReject 提出逐试次剔除与局部插值建议"), requires=["epochs"],produces=["review"],
        step="detect_epoch_artifacts", impl_path="eeg_harness.pipeline.trial_review.propose"))
    register(ToolSpec(name="apply_epoch_repairs",version="1.0",kind="process",
        summary_zh=N_("应用人工复核的 AutoReject 建议并保存新版分段"), requires=["epochs","review"],produces=["epochs"],
        step="apply_epoch_repairs", impl_path="eeg_harness.pipeline.trial_review.apply_review",retry_safe=False))
    register(ToolSpec(
        name="artifact_removal_ica", version="1.0", kind="review",
        summary_zh=N_("高导联 ICA 去眼电（成分复核）"),
        requires=["raw"], produces=["raw", "figure"],
        mandatory_gate="review_ica", invalidation_tier="L3", step="ica_review", impl_path="eeg_harness.pipeline.steps.step_ica",
        retry_safe=False))
    register(ToolSpec(
        name="apply_removal_decision", version="1.0", kind="review",
        summary_zh=N_("应用人工剔除决定（remove=[] 是有效决定）"),
        requires=["raw"], produces=["raw"],
        step="apply_ica", impl_path="eeg_harness.pipeline.steps.step_apply_ica",
        retry_safe=False))
    register(ToolSpec(
        name="build_epochs", version="1.0", kind="process",
        summary_zh=N_("条件分段（支持重叠条件）"),
        requires=["raw"], produces=["epochs"],
        mandatory_gate="review_epochs", invalidation_tier="L2", step="build_epochs", impl_path="eeg_harness.pipeline.overlap_epochs.build_epochs"))
    register(ToolSpec(
        name="condition_average", version="1.0", kind="process",
        summary_zh=N_("条件平均与 ERP 图"),
        requires=["epochs"], produces=["evoked", "figure"],
        step="compute_erp", impl_path="eeg_harness.pipeline.steps.step_erp"))
    register(ToolSpec(
        name="extract_metrics", version="1.0", kind="process",
        summary_zh=N_("提取 long-format 指标表"),
        requires=["epochs"], produces=["table"],
        step="compute_metrics", impl_path="eeg_harness.pipeline.steps.step_metrics"))
    register(ToolSpec(
        name="run_stats", version="1.0", kind="stats",
        summary_zh=N_("按分析规格统计（先确认规格再计算）"),
        params={"metrics_path": str}, optional_params={"subject_table_path": str},
        requires=[], produces=["table", "figure"],
        step="run_stats", impl_path="eeg_harness.stats.run_spec", retry_safe=False))
    register(ToolSpec(
        name="plot_diff_wave", version="1.1", kind="plot",
        summary_zh=N_("单记录两条件描述性差异波"),
        params={"conditions": list}, optional_params={"channel": str, "alpha": float},
        requires=["epochs"], produces=["figure"],
        step="plot_diff_wave",
        impl_path="eeg_harness.pipeline.steps.step_plot_diff_wave"))
    register(ToolSpec(
        name="report_select", version="1.0", kind="report",
        summary_zh=N_("报告选材（绑定产物 ID 与版本）"),
        params={"artifact_id": str}, optional_params={"chapter": str},
        produces=[], impl_path="eeg_harness.desktop.app.MainWindow.add_to_report"))
    register(ToolSpec(
        name="generate_report", version="1.1", kind="report",
        summary_zh=N_("按冻结的 ReportProfile 生成报告草稿、HTML 预览和可追溯内容包（草稿 · 待签署）"),
        params={"profile": dict}, optional_params={"template_path": str, "selection_path": str},
        requires=[], produces=["report", "report_bundle", "report_preview"],
        mandatory_gate="report_final", invalidation_tier="L0", step="generate_report", impl_path="eeg_harness.pipeline.steps.step_report"))


_register_defaults()
_register_study_tools()

# Public parameter contracts for the registered measurement family.
_MEASURE_SCHEMAS = {
    "extract_spectral": {"type":"object", "properties": {
        "bands":{"type":"object", "additionalProperties":{"type":"array", "items":{"type":"number"},"minItems":2,"maxItems":2}},
        "channels":{"type":"array","items":{"type":"string"}}, "estimator":{"type":"string","enum":["welch","multitaper"]},
        "segment_s":{"type":"number","exclusiveMinimum":0}, "reference_hz":{"type":"number"},
        "ratios":{"type":"object"}, "asymmetry":{"type":"object"}, "entropy_order":{"type":"integer","minimum":2},
        "sample_order":{"type":"integer","minimum":1}, "tolerance":{"type":"number","exclusiveMinimum":0}},
        "required":["bands"],"additionalProperties":False},
    "extract_tfr": {"type":"object","properties": {
        "freqs":{"type":"array","items":{"type":"number","exclusiveMinimum":0},"minItems":1},"n_cycles":{"oneOf":[{"type":"number","exclusiveMinimum":0},{"type":"string","enum":["linear_vary"]},{"type":"array","items":{"type":"number","exclusiveMinimum":0}}]},
        "channels":{"type":"array","items":{"type":"string"}},"rois":{"type":"object"},"bands":{"type":"object"},"windows":{"type":"object"},
        "baseline_mode":{"type":"string","enum":["none","subtract","db","percent","zscore"]},"baseline_ms":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2}},
        "required":["freqs"],"additionalProperties":False},
    "extract_connectivity": {"type":"object","properties": {
        "bands":{"type":"object","additionalProperties":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2}},
        "channels":{"type":"array","items":{"type":"string"}},"threshold":{"type":"number","minimum":0,"maximum":1},
        "rank_rtol":{"type":"number","exclusiveMinimum":0},"density":{"type":["number","null"],"minimum":0,"maximum":1}},
        "required":["bands"],"additionalProperties":False},
    "extract_mi": {"type":"object","properties":{"channels":{"type":"array","items":{"type":"string"}},"robust_trials":{"type":"boolean"},"mad_threshold":{"type":"number","exclusiveMinimum":0}},"additionalProperties":False},
}
for _name, _schema in _MEASURE_SCHEMAS.items():
    _spec = REGISTRY[_name]
    _spec.json_schema = {"type":"object","properties":{"spec":_schema},"required":["spec"],"additionalProperties":False}
    _spec.consumes = ["epochs"]
    _spec.produces = ["feature_result"]
    _spec.invalidation_tier = "L1"
REGISTRY["build_epochs"].mandatory_gate = "review_epochs"
REGISTRY["build_resting_epochs"].mandatory_gate = "review_epochs"
REGISTRY["artifact_removal_ica"].mandatory_gate = "review_ica"
REGISTRY["generate_report"].mandatory_gate = "report_final"


# Local object actions. External access remains governed by control_contracts().
RECORD_ACTIONS = {
    "epoch_image": ToolSpec("epoch_image", "1", "plot", N_("单导联试次热图"), {"channel": str},
                            requires=["epochs"], produces=["view"]),
    "alpha_wpli": ToolSpec("alpha_wpli", "1", "stats", N_("追加 Alpha wPLI"),
                            requires=["reviewed_epochs"], produces=["feature"]),
}


VALID_ACTION_CLASSES = {"render_only", "append_compute", "fork_derive"}


ACTION_CAPABILITIES: dict[str, dict] = {
    "epoch_image": {
        "plugin_id": "epoch_image",
        "version": "1.0",
        "action_class": "render_only",
        "requires": ["epochs"],
        "scope": "record",
        "compute_params_schema": {},
        "view_params_schema": {"channel": "str"},
        "outputs": ["view"],
        "summary": N_("单导联试次热图"),
    },
    "alpha_wpli": {
        "plugin_id": "alpha_wpli",
        "version": "1.0",
        "action_class": "append_compute",
        "requires": ["reviewed_epochs"],
        "scope": "record",
        "compute_params_schema": {"band": "str"},
        "view_params_schema": {"display_mode": "str", "channel": "str"},
        "outputs": ["feature", "view"],
        "summary": N_("追加 Alpha wPLI"),
    },
    "fork_kde": {
        "plugin_id": "fork_kde",
        "version": "1.0",
        "action_class": "fork_derive",
        "requires": ["reviewed_epochs", "erp"],
        "scope": "record",
        "compute_params_schema": {"aggregator": "str"},
        "view_params_schema": {"channel": "str", "conditions": "list"},
        "outputs": ["evoked", "comparison"],
        "summary": N_("切换 KDE 稳健聚合派生版本"),
    },
    "fork_lowpass": {
        "plugin_id": "fork_lowpass",
        "version": "1.0",
        "action_class": "fork_derive",
        "requires": ["raw_high_bw"],
        "scope": "record",
        "compute_params_schema": {"l_freq": "float", "h_freq": "float"},
        "view_params_schema": {"channel": "str"},
        "outputs": ["raw", "epochs", "evoked", "comparison"],
        "summary": N_("调整低通滤波派生版本"),
    },
}


def validate_capability_registry(caps: dict[str, dict] | None = None) -> list[dict]:
    """Validate uniqueness and action_class constraints of plugin capability schemas."""
    items = list((caps or ACTION_CAPABILITIES).values())
    seen: set[str] = set()
    for cap in items:
        pid = str(cap.get("plugin_id") or "").strip()
        if not pid or pid in seen:
            raise ValueError(tr("插件能力编号重复或为空：{pid}", pid=pid))
        seen.add(pid)
        aclass = cap.get("action_class")
        if aclass not in VALID_ACTION_CLASSES:
            raise ValueError(tr("未知动作类别：{aclass}", aclass=aclass))
    return items


def project_capabilities(context_snapshot: dict | None = None) -> list[dict]:
    """Project redacted plugin capabilities with dynamic availability and reason codes."""
    ctx = context_snapshot or {}
    caps = validate_capability_registry()
    has_epochs = bool(ctx.get("has_epochs"))
    has_reviewed_epochs = bool(ctx.get("has_reviewed_epochs"))
    has_erp = bool(ctx.get("has_erp"))
    has_high_bw_raw = bool(ctx.get("has_high_bw_raw"))
    out = []
    for cap in caps:
        reqs = set(cap.get("requires") or [])
        reason_code = ""
        available = True
        if "epochs" in reqs and not has_epochs:
            available = False
            reason_code = "missing_epochs_averaged_only" if has_erp else "missing_epochs"
        elif "reviewed_epochs" in reqs and not has_reviewed_epochs:
            available = False
            reason_code = "missing_reviewed_epochs" if has_epochs else "missing_epochs"
        elif "erp" in reqs and not has_erp:
            available = False
            reason_code = "missing_erp_step"
        elif "raw_high_bw" in reqs and not has_high_bw_raw:
            available = False
            reason_code = "missing_high_bandwidth_raw"
        out.append(
            {
                "plugin_id": cap["plugin_id"],
                "version": cap["version"],
                "action_class": cap["action_class"],
                "requires": list(cap["requires"]),
                "scope": cap["scope"],
                "compute_params_schema": dict(cap["compute_params_schema"]),
                "view_params_schema": dict(cap["view_params_schema"]),
                "outputs": list(cap["outputs"]),
                "available": available,
                "reason_code": reason_code,
            }
        )
    return out
