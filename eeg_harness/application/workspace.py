# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..i18n import localized_job_error, tr

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..agent.planner import default_spec, parse_with_llm
from ..core.file_inspector import (
    READABLE,
    detect_cohort_schema_drift,
    inspect_directory,
    inspect_file,
)
from ..core.objects import AnalysisSpec, Event, Plan, PlanStep, new_id, now_iso, object_hash, sha256_file
from ..core.store import JobState, JobStore
from ..pipeline.runner import Runner, create_job
from .sessions import SessionStore


class WorkspaceService:
    def __init__(self, store: JobStore, runner: Runner | None = None):
        self.store = store
        self.runner = runner or Runner(store)
        self.sessions = SessionStore(store.root / "_sessions")

    def new_session(self) -> dict:
        return self.sessions.create()

    def inspect_session_input(self, session_id: str) -> list[dict]:
        session = self.sessions.get(session_id)
        source = session["draft"].get("input")
        if not source:
            return []
        items = []
        for selected in session["draft"].get("worklist_paths") or [source]:
            path = Path(selected)
            items.extend(inspect_directory(path) if path.is_dir() and path.suffix.lower() != ".mff" else [inspect_file(path)])
        return [item.to_dict() for item in items]

    def session_summary(self, session_id: str) -> dict:
        session = self.sessions.get(session_id)
        draft = session["draft"]
        inspections = self.inspect_session_input(session_id)
        objects = sorted({item["object_type"] for item in inspections if item["object_type"] != "unknown"})
        unreadable = [item for item in inspections if item["status"] != READABLE]
        companions = [
            {"path": item["path"], "object_type": item["object_type"], "reason": item.get("reason") or ""}
            for item in inspections
            if item.get("object_type") in {"companion", "events_only"}
        ]
        drift = detect_cohort_schema_drift(inspections)
        quality_alerts = []
        for item in inspections:
            qc = (item.get("metadata") or {}).get("signal_quality") or {}
            if qc and (qc.get("blocking_codes") or qc.get("warnings")):
                quality_alerts.append({
                    "path": item["path"],
                    "status": qc.get("status"),
                    "blocking_codes": qc.get("blocking_codes") or [],
                    "issues": qc.get("issues") or [],
                    "recommended_bad_channels": qc.get("recommended_bad_channels") or [],
                    "suggested_scale_factor": qc.get("suggested_scale_factor"),
                })
        config_path = draft.get("config") or ""
        overrides: list[str] = []
        if config_path:
            try:
                payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
                values = payload.get("values") or payload.get("config") or payload
                overrides = sorted(k for k in values if not k.startswith("_") and k not in {
                    "profile_id", "description", "analysis_spec", "spec",
                })
            except (OSError, json.JSONDecodeError, AttributeError) as exc:
                overrides = [tr("配置读取失败：{error}", error=exc)]
        return {
            "input_scope": {
                "value": draft.get("input") or None,
                "records": len(inspections),
                "note": "尚未选择数据" if not draft.get("input") else "",
            },
            "data_understanding": {
                "value": objects or None,
                "issues": [{"path": item["path"], "reason": item["reason"]} for item in unreadable],
                "cohort_schema_drift": drift,
                "isolated_companions": companions,
                "quality_alerts": quality_alerts,
            },
            "cohort_schema_drift": drift,
            "isolated_companions": companions,
            "quality_alerts": quality_alerts,
            "goal": {"value": draft.get("goal") or None, "note": "发送请求时确定"},
            "config": {"value": config_path or None, "overrides": overrides,
                       "note": "未选择配置时将明确显示内置档案" if not config_path else ""},
            "mode": {"value": draft.get("mode") or "semi_auto",
                     "review_stages": "按配置与请求确定"},
            "outputs": {"value": draft.get("outputs") or [], "note": "由本次请求与配置确定"},
            "selections": session["selections"],
            "artifact_refs": session["artifact_refs"],
        }

    def create_executions(self, session_id: str, text: str, *, guided=False, send_model=False, trigger_message_id=None, deduplicate: bool = False, exclude_paths: set[str] | None = None) -> dict:
        session = self.sessions.get(session_id)
        draft = session["draft"]
        selected_input = draft.get("input") or ""
        protocol = None
        if ident := draft.get("protocol_id"):
            from .protocols import load
            protocol = load(self.store.root,ident)
            if not draft.get("protocol_matches") or set(draft.get("worklist_paths") or [])!=set(draft["protocol_matches"]):
                raise ValueError(tr("请先核对课题方案匹配清单"))
            from .protocols import binding
            for path, match in draft["protocol_matches"].items():
                if not isinstance(match,dict) or binding(path)!=match.get("binding"):
                    raise ValueError(tr("记录或伴随文件在预检后发生变化，请重新拖入"))
            guided=True
        from .wide_stats import from_chat, create_execution
        if wide := from_chat(text, selected_input, send_model):
            request, model, warnings = wide
            run = create_execution(self, session_id, text, request, model=model, trigger_message_id=trigger_message_id)
            return {"runs": [run], "issues": [], "warnings": warnings, "inspections": [],
                    "model_assisted": bool(model)}
        if guided:
            from ..agent.planner import parse_request
            parsed = parse_request(text, selected_input)
        else:
            parsed = parse_with_llm(text, selected_input)
        inspections = self.inspect_session_input(session_id)
        excluded_norm = {str(Path(p).resolve()) for p in (exclude_paths or set()) if p}
        runnable = [
            item for item in inspections
            if item["status"] == READABLE and str(Path(item["path"]).resolve()) not in excluded_norm
        ]
        companions = [item for item in inspections if item["object_type"] in {"companion", "events_only"}]
        drift = detect_cohort_schema_drift(inspections)
        issues = [f"{item['path']}：{item['reason']}" for item in inspections if item["status"] != READABLE]
        refs = session.get("artifact_refs") or []
        table_refs = [ref for ref in refs if ref["kind"] in {"metrics", "table", "input_table"}]

        targets: list[dict | None]
        if runnable:
            targets = [item for item in runnable if item["object_type"] in {"raw", "epochs", "metrics"}]
            if not targets:
                targets = []
        elif selected_input:
            targets = []
        else:
            targets = [None]
        if not selected_input and table_refs:
            targets = [None]
        if selected_input and not targets:
            companion_notes = [f"{c['path']}：{c.get('reason') or tr('伴生/纯事件文件已隔离')}" for c in companions]
            return {"runs": [], "issues": issues or companion_notes or [tr("所选输入没有可执行的 Raw、Epochs 或指标表")],
                    "isolated_companions": companions, "cohort_schema_drift": drift,
                    "inspections": inspections}

        from ..core.identity import pending_sources, source_key
        pending = pending_sources(self.store.root)
        if pending and any(item and source_key(item["path"]) in pending for item in targets):
            raise ValueError(tr("记录来源待核，请先在数据管理中核实来源"))
        config_path = "" if protocol else draft.get("config") or ""
        config_payload = self._load_config(config_path) if config_path else {}
        runs = []
        seen_hashes: dict[str, str] = {}
        duplicates: list[dict[str, Any]] = []
        model_warnings = []
        model_plan = None
        if guided and any(target and target["object_type"] == "raw" for target in targets):
            from .guided import draft_plan
            model_plan, model_warnings = draft_plan(text, selected_input, send_model)
        for target in targets or [None]:
            if target and target.get("path") and Path(target["path"]).is_file():
                fhash = sha256_file(target["path"])
                if fhash in seen_hashes:
                    duplicates.append({
                        "path": target["path"],
                        "duplicate_of": seen_hashes[fhash],
                        "sha256": fhash,
                        "reason": "duplicate_sha256",
                    })
                    issues.append(tr("同批次重复文件已自动去重（SHA-256 相同）：{path}", path=target["path"]))
                    if deduplicate:
                        continue
                else:
                    seen_hashes[fhash] = target["path"]
            if target and target["object_type"] == "metrics" and parsed.intent not in {
                    "run_stats_only", "run_erp_with_stats"}:
                issues.append(tr("指标表只进入表格与统计入口：{path}", path=target["path"]))
                continue
            is_guided = guided and target and target["object_type"] == "raw"
            if is_guided:
                from copy import deepcopy
                from .guided import compile_raw
                plan = deepcopy(model_plan)
                plan.job_id = new_id("JOB")
                compile_raw(plan, mode=draft.get("mode") or "semi_auto",
                            explicit_spec=bool(config_payload.get("spec") or config_payload.get("analysis_spec")),
                            outputs=(protocol["outputs"] if protocol else draft.get("outputs")) or [])
            else:
                plan = parsed.to_plan(text)
            if target:
                plan.input_root = target["path"]
            if target and target["object_type"] == "metrics":
                parsed.metrics_path = target["path"]
                for step in plan.steps:
                    if step.name == "run_stats":
                        step.params["metrics_path"] = target["path"]
                plan.intent = "run_stats_only"
                plan.steps = [step for step in plan.steps if step.name in {"run_stats", "generate_report"}]
                if not any(step.name == "run_stats" for step in plan.steps):
                    plan.steps.insert(0, PlanStep(id="step_stats", name="run_stats",
                                                  params={"metrics_path": target["path"]},
                                                  gate="stats_decisions"))
            elif table_refs and parsed.intent == "run_stats_only":
                ref_path = self._artifact_absolute_path(table_refs[-1])
                for step in plan.steps:
                    if step.name == "run_stats":
                        step.params["metrics_path"] = str(ref_path)
            if protocol:
                from copy import deepcopy
                values=deepcopy(protocol["values"])
                values["intake"]["conditions"]=draft["protocol_matches"][target["path"]]["conditions"]
                self._apply_config(plan, {"values":values},self.store.root/"_protocols"/(ident+".json"))
                plan.parsed["protocol_id"]=ident
            else:
                self._apply_config(plan, config_payload, config_path)
            if not is_guided:
                self._apply_outputs(plan, draft.get("outputs") or [])
                if target:
                    self._adapt_to_object(plan, target)
                self._apply_mode(plan, draft.get("mode") or "semi_auto")
            overrides = plan.parsed.get("config_overrides") or {}
            if overrides.get("eog_cleanup") == "wavelet_rls":
                if not is_guided or not target or target["object_type"] != "raw":
                    raise ValueError(tr("小波去眼电需要已登记的连续脑电与人工复核流程"))
                if overrides.get("reference_stage") == "post_ica":
                    raise ValueError(tr("小波去眼电流程请使用预处理阶段的参考方式"))
                index = next(i for i, step in enumerate(plan.steps) if step.name == "ica_review")
                plan.steps[index:index+2] = [PlanStep("guided_wavelet", "preview_wavelet_eog", gate="review_eog"),
                                             PlanStep("guided_wavelet_apply", "apply_wavelet_eog")]
                plan.requires_review = [step.gate for step in plan.steps if step.gate]
            if ((overrides.get("artifact_detection") or {}).get("detector") == "autoreject"
                    and target and target["object_type"] in {"raw","epochs"}):
                build = next((i for i,s in enumerate(plan.steps) if s.name == "build_epochs"), None)
                if target["object_type"] == "raw" and build is None:
                    raise ValueError(tr("AutoReject 需要先执行分段"))
                pos = 0 if build is None else build+1
                gate = None if build is None else plan.steps[build].gate
                if build is not None and gate == "review_epochs":
                    plan.steps[build].gate = None
                plan.steps[pos:pos] = [
                    PlanStep("ar_detect", "detect_epoch_artifacts", gate="review_autoreject"),
                    PlanStep("ar_apply", "apply_epoch_repairs", gate="review_epochs" if gate=="review_epochs" else None)]
                plan.requires_review = [s.gate for s in plan.steps if s.gate]
            plan.parsed["goal"] = text
            plan.parsed["run_input_snapshot"] = {
                "path": plan.input_root,
                "sha256": sha256_file(plan.input_root) if plan.input_root and Path(plan.input_root).is_file() else "",
            }
            plan.parsed["session_id"] = session_id
            plan.plan_hash = ""
            plan.plan_hash = object_hash(plan.to_dict())
            spec = self._spec_for_plan(plan, config_payload)
            job = create_job(self.store, plan, spec)
            self.runner._build_config(plan)
            self.store.append_event(Event(now_iso(), plan.job_id, "user", "plan.confirmed",
                                          detail={"session_id": session_id, "steps": len(plan.steps),
                                                  "mode": draft.get("mode"), "config_path": config_path}))
            run = {
                "job_id": plan.job_id,
                "request": text,
                "input_root": plan.input_root,
                "config_path": config_path,
                "config_sha256": sha256_file(config_path) if config_path else "",
                "inspection": target,
                "created_at": now_iso(),
            }
            self.sessions.link_run(session_id, run, trigger_message_id)
            runs.append(run)
        self.sessions.update_draft(session_id, goal=text)
        warnings = list(parsed.warnings) + model_warnings
        if drift.get("detected") and drift.get("message"):
            warnings.append(drift["message"])
        return {"runs": runs, "issues": issues, "duplicates": duplicates, "warnings": warnings,
                "isolated_companions": companions, "cohort_schema_drift": drift,
                "inspections": inspections, "model_assisted": bool(model_plan and model_plan.source == "llm")}

    def retry(self, session_id: str, job_id: str) -> dict:
        session = self.sessions.get(session_id)
        if not any(run["job_id"] == job_id for run in session["runs"]):
            raise ValueError(tr("该执行不属于当前对话"))
        job = self.store.load_job(job_id)
        if job["state"] != JobState.FAILED:
            raise ValueError(tr("只有失败执行可以单独重试"))
        job.update({"state": JobState.CREATED, "error": None, "cancel_requested": False})
        self.store.save_job(job)
        self.store.append_event(Event(now_iso(), job_id, "user", "job.retry"))
        return job

    def generate_batch_reports(self, session_id: str, output_dir: str | Path,
                               profile_override: dict | None = None) -> dict:
        """Render every run in a session, retaining runs without a bundle."""
        from ..report.batch import render_batch
        from ..report.bundle import ReportBundle
        from ..report.profile import ReportProfile
        from ..config.resolver import load_json
        session = self.sessions.get(session_id)
        bundles, excluded = [], []
        for run in session.get("runs") or []:
            job_id = run["job_id"]
            path = self.store.job_dir(job_id) / "work" / "report_bundle.json"
            if path.is_file():
                try:
                    bundles.append(ReportBundle.load(path))
                except Exception as exc:
                    excluded.append({"job_id": job_id, "state": self.store.load_job(job_id).get("state", "unknown"),
                                     "reason": tr("报告内容包不可读：{type}: {error}", type=type(exc).__name__, error=localized_job_error(str(exc)))})
                continue
            job = self.store.load_job(job_id)
            state = job.get("state", "unknown")
            excluded.append({"job_id": job_id, "state": state,
                             "reason": tr("待人工复核") if state == JobState.AWAITING_REVIEW
                             else (localized_job_error(job) or tr("尚未生成报告内容包"))})
        if bundles:
            base = bundles[0].profile
        else:
            base = load_json(Path(__file__).parents[1] / "config" / "presets" / "report_default.json")
        if profile_override:
            def merge(left, right):
                out = dict(left or {})
                for key, value in (right or {}).items():
                    if isinstance(value, dict) and isinstance(out.get(key), dict):
                        out[key] = merge(out[key], value)
                    else:
                        out[key] = value
                return out
            base = merge(base, profile_override)
        profile = ReportProfile.from_dict(base)
        if not bundles and not excluded:
            raise ValueError(tr("当前对话没有可纳入批次的执行记录"))
        return render_batch(bundles, profile, output_dir, excluded=excluded)

    def _artifact_absolute_path(self, ref: dict) -> Path:
        return self.store.job_dir(ref["job_id"]) / "work" / ref["path"]

    @staticmethod
    def _load_config(path: str) -> dict:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(tr("配置文件不存在：{path}", path=source))
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(tr("配置 JSON 顶层必须是对象"))
        return payload

    @staticmethod
    def _apply_config(plan: Plan, payload: dict, config_path: str) -> None:
        if not payload:
            return
        profile_id = payload.get("profile_id")
        if profile_id:
            plan.profile_id = profile_id
        values = payload.get("values") or payload.get("config") or {
            k: v for k, v in payload.items()
            if k not in {"profile_id", "description", "analysis_spec", "spec"}
        }
        if not isinstance(values, dict):
            raise ValueError(tr("配置 values/config 必须是对象"))
        values = dict(values)
        if plan.parsed.get("guided"):
            from ..pipeline.intake import template_mapping
            legacy = template_mapping(values)
            if legacy:
                values["intake"] = {"conditions": legacy, **(values.get("intake") or {})}
            values.pop("confirmed_intake", None)
        plan.parsed["config_ref"] = str(Path(config_path).resolve())
        plan.parsed["config_overrides"] = values
        plan.parsed["overridden_fields"] = sorted(values)

    @staticmethod
    def _spec_for_plan(plan: Plan, payload: dict) -> AnalysisSpec | None:
        if not any(step.name == "run_stats" for step in plan.steps):
            return None
        raw_spec = payload.get("analysis_spec") or payload.get("spec")
        if raw_spec:
            if not isinstance(raw_spec, dict):
                raise ValueError(tr("analysis_spec 必须是对象"))
            allowed = {item.name for item in fields(AnalysisSpec)}
            unknown = set(raw_spec) - allowed
            if unknown:
                raise ValueError(tr("analysis_spec 含未知字段：{fields}", fields=", ".join(sorted(unknown))))
            spec = AnalysisSpec.from_dict(dict(raw_spec))
            errors = spec.validate()
            if errors:
                raise ValueError("；".join(errors))
            return spec
        if plan.intent == "run_stats_only":
            return AnalysisSpec(spec_id=new_id("SPEC"), dv="", between=[], within=[], subject="",
                                model="rm_anova", correction="none")
        return default_spec()

    @staticmethod
    def _adapt_to_object(plan: Plan, inspection: dict) -> None:
        kind = inspection["object_type"]
        plan.parsed["object_type"] = kind
        if kind == "epochs":
            plan.steps = [step for step in plan.steps if step.name in {
                "compute_erp", "compute_metrics", "run_stats", "generate_report",
                "plot_diff_wave",
            }]
            plan.intent = "continue_epochs"
        plan.requires_review = [step.gate for step in plan.steps if step.gate]

    @staticmethod
    def _apply_outputs(plan: Plan, outputs: list[str]) -> None:
        if not outputs:
            return
        selected = set(outputs)
        steps = []
        for step in plan.steps:
            if step.name == "generate_report" and "report" not in selected:
                continue
            if step.name == "run_stats" and "stats" not in selected:
                continue
            if step.name in {"compute_erp", "compute_metrics"} and not ({"erp", "stats"} & selected):
                continue
            if step.name in {"plot_diff_wave",} and step.name not in selected:
                continue
            steps.append(step)
        existing = {step.name for step in steps}
        insert_at = next((i for i, step in enumerate(steps) if step.name in {"run_stats", "generate_report"}), len(steps))
        additions = []
        for name in ("plot_diff_wave",):
            if name in selected and name not in existing:
                additions.append(PlanStep(id=name, name=name))
        plan.steps = steps[:insert_at] + additions + steps[insert_at:]
        plan.parsed["requested_outputs"] = sorted(selected)

    @staticmethod
    def _apply_mode(plan: Plan, mode: str) -> None:
        plan.parsed["mode"] = mode
        if mode == "auto":
            for step in plan.steps:
                step.gate = None
            plan.requires_review = []
        elif mode == "semi_auto":
            plan.requires_review = [step.gate for step in plan.steps if step.gate]
        else:
            plan.requires_review = [step.gate for step in plan.steps if step.gate]
