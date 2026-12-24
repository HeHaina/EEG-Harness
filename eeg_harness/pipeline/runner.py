# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""执行器：按 plan 逐步执行，遇到 gate 停下等人复核。"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from ..core.objects import (
    DEFAULT_PROFILES,
    AnalysisSpec,
    Artifact,
    ArtifactManifest,
    Event,
    Plan,
    PlanStep,
    Profile,
    ReviewDecision,
    new_id,
    now_iso,
    object_hash,
)
from ..core.store import JobState, JobStore
from ..i18n import SOURCE_LANG, source_language_scope, tr
from .steps import STEP_REGISTRY, Context
from ..config.resolver import load_json, resolve_config

BLOCKING_GATES = {"stats_decisions", "report_final", "review_wide_stats"}


def deep_merge(base: dict, patch: dict) -> dict:
    """递归合并 dict；patch 的叶子覆盖 base，list/标量整体替换。"""
    out = dict(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def epoch_review_details(manifest: ArtifactManifest, slots: dict, config: dict) -> tuple[dict, dict]:
    """Build the same version-bound review for pipeline and workbench epochs."""
    evidence = {"artifact_id": slots.get("epochs", {}).get("id")}
    artifact = manifest.get(evidence["artifact_id"])
    ameta = dict(artifact.meta) if artifact else {}
    qc_uv = ameta.get("threshold_uv") or ameta.get("qc_threshold_uv") or config.get("epoch_qc_uv") or 200.0
    qc_mode = ameta.get("qc_mode") or config.get("epoch_qc_mode") or "adaptive"
    evidence.update({
        "epoch_qc_uv": float(qc_uv),
        "epoch_qc_mode": str(qc_mode),
        "n_epochs": ameta.get("n_epochs"),
        "suggested_rejected_indices": list(ameta.get("suggested_rejected_indices") or []),
    })
    proposal = {"action": "review_epochs", "suggested_rejected_uids": list(ameta.get("suggested_rejected_uids") or [])}
    branches = {slot[7:]: value["id"] for slot, value in slots.items() if slot.startswith("epochs:")}
    if branches:
        evidence["branch_artifacts"] = branches
        branch_details = {}
        proposal_branches = {}
        for k, a in branches.items():
            bart = manifest.get(a)
            bmeta = dict(bart.meta) if bart else {}
            proposal_branches[k] = list(bmeta.get("suggested_rejected_uids") or [])
            branch_details[k] = {
                "artifact_id": a,
                "n_epochs": bmeta.get("n_epochs"),
                "suggested_rejected_uids": list(bmeta.get("suggested_rejected_uids") or []),
                "suggested_rejected_indices": list(bmeta.get("suggested_rejected_indices") or []),
                "epoch_qc_uv": float(bmeta.get("threshold_uv") or bmeta.get("qc_threshold_uv") or qc_uv),
                "epoch_qc_mode": str(bmeta.get("qc_mode") or qc_mode),
            }
        proposal["branches"] = proposal_branches
        evidence["branch_details"] = branch_details
    return proposal, evidence


class Runner:
    def __init__(self, store: JobStore, profiles: dict[str, Profile] | None = None):
        self.store = store
        self.profiles = profiles or DEFAULT_PROFILES

    # ------------------------------------------------------------ 公开入口
    def run(self, job_id: str, max_steps: int = 50, *, on_event=None, cancel_token=None) -> dict:
        observer = self.store.event_observer
        previous = getattr(observer, "callback", None)
        try:
            if on_event is not None:
                observer.callback = on_event
            return self._run(job_id, max_steps, cancel_token)
        finally:
            observer.callback = previous

    def _run(self, job_id, max_steps, cancel_token):
        """推进任务，直到遇到未决闸门或全部完成。"""
        job = self.store.load_job(job_id)
        if job["state"] in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
            return job

        plan = self.store.load_plan(job_id)
        manifest = self.store.load_manifest(job_id)
        spec = self.store.load_spec(job_id)
        config = self.store.load_config(job_id) or self._build_config(plan)
        if plan.parsed.get("mode") == "auto" and not plan.parsed.get("guided"):
            required = {"inspect_input":"review_intake", "ica_review":"review_ica", "build_epochs":"review_epochs", "build_resting_epochs":"review_epochs",
                        "run_stats":"stats_decisions", "generate_report":"report_final"}
            for step in plan.steps:
                if not step.gate and step.id not in job["completed_steps"] and step.name in required:
                    step.gate = required[step.name]
            plan.requires_review = [step.gate for step in plan.steps if step.gate]
        for step in plan.steps:
            if not step.gate or step.id not in job["completed_steps"]:
                continue
            review = self.store.load_review(job_id, step.gate)
            if review and review.decision == "pending":
                return job

        ctx = Context(
            store=self.store,
            job_id=job_id,
            plan=plan,
            spec=spec,
            config=config,
            profile=self.profiles.get(plan.profile_id, self.profiles["erp_default"]),
            manifest=manifest,
            work=self.store.job_dir(job_id) / "work",
        )
        ctx.work.mkdir(parents=True, exist_ok=True)

        if config.get("require_event_semantics"):
            import platform
            import mne
            from .. import __version__
            from ..core.objects import sha256_file
            source = Path(plan.input_root)
            ctx.store._write_json(ctx.path("run_manifest.json"), {
                "template_version":config.get("template_version"),
                "input_sha256":sha256_file(source) if source.is_file() else (plan.parsed.get("run_input_snapshot") or {}).get("sha256"),
                "parameters":config, "eeh_version":__version__, "mne_version":mne.__version__, "python":platform.python_version()})
        if not job["completed_steps"]:
            from .preflight import preflight_check
            source = Path(plan.input_root)
            input_bytes = source.stat().st_size if source.is_file() else 0
            if plan.input_root and source.is_dir():
                input_bytes=max((p.stat().st_size for p in source.rglob("*") if p.is_file()), default=0)
            with source_language_scope():
                check = preflight_check(plan, config, ctx.work, input_bytes=input_bytes)
            for w in check["warnings"]:
                self.store.append_event(Event(now_iso(), job_id, "system", "preflight.warning", w["step"], w))
            if check["errors"]:
                job.update(state=JobState.FAILED, error="；".join(e["message"] for e in check["errors"]))
                self.store.append_event(Event(now_iso(), job_id, "system", "preflight.failed", detail=check))
                return self.store.save_job(job)
        if not job["completed_steps"] and plan.parsed.get("reuse_preprocess"):
            from .reuse import verified_parent_intake
            if verified_parent_intake(ctx):
                for step in plan.steps:
                    if step.name == "inspect_input" and step.gate == "review_intake":
                        step.gate = None
                        ctx.event("intake.reused", step.id, {"parent": plan.parsed["forked_from"]})
        if not job["completed_steps"] and (plan.parsed.get("reuse_clean_raw") or plan.parsed.get("reuse_reviewed_epochs")):
            from .reuse import reuse_clean_raw, reuse_reviewed_epochs
            with source_language_scope():
                prefix = reuse_clean_raw(ctx) or []
                if plan.parsed.get("reuse_reviewed_epochs"):
                    ep_steps = reuse_reviewed_epochs(ctx) or []
                    for sid_step in ep_steps:
                        if sid_step not in prefix:
                            prefix.append(sid_step)
            if prefix:
                job["completed_steps"] = prefix
                job["active_artifacts"] = self.store.load_job(job_id).get("active_artifacts", {})
                self.store.save_manifest(ctx.manifest)
                self.store.save_job(job)
        executed = 0
        # 新上下文重建：把已完成闸门的决定重新放进 ctx.state，
        # 否则"剔除了哪几个成分"只存在于上一次进程的内存里。
        # 注意：闸门步骤执行时就会写入 completed_steps，然后才暂停等复核；
        # 所以已决闸门的语义必须在这里处理，主循环根本看不到它们。
        for rv in self.store.load_reviews(job_id):
            if rv.decision == "pending":
                continue
            # 统计/报告闸门被拒绝：停住，不产生获批结果（修改规格后由
            # reset_stats_gate 重开闸门并重算）
            if rv.decision == "reject" and (rv.gate in BLOCKING_GATES or (rv.applied or {}).get("pause_after_reject")):
                gate_step = next((s for s in plan.steps if s.gate == rv.gate), None)
                if gate_step and gate_step.id in job["completed_steps"]:
                    job["state"] = JobState.AWAITING_REVIEW
                    job["current_step"] = gate_step.id
                    self.store.save_job(job)
                    self.store.append_event(Event(
                        now_iso(), job_id, "system", "gate.rejected_block", rv.gate,
                        {"note": "闸门被拒绝：不产生获批结果；修改规格后将自动重开闸门并重算"}))
                    return job
            # 重建时若统计复核带着规格补丁，run_stats 必须重跑，否则"新规格旧结果"
            if rv.gate == "stats_decisions" and (rv.applied or {}).get("spec_patch"):
                gate_idx = next((i for i, s in enumerate(plan.steps)
                                 if s.gate == "stats_decisions"), None)
                if gate_idx is not None:
                    drop = {s.id for s in plan.steps[gate_idx:]}
                    job["completed_steps"] = [s for s in job["completed_steps"] if s not in drop]
            self._apply_review(ctx, rv.gate, rv, reconstruct=True)

        def stopped_at(boundary):
            if cancel_token is None:
                return False
            checkpoint = getattr(cancel_token, "checkpoint", None)
            return checkpoint(boundary) if checkpoint else cancel_token.is_cancelled()

        for step in plan.steps:
            if step.id in job["completed_steps"]:
                continue
            if stopped_at(f"before_step:{job_id}:{step.id}"):
                job.update(state=JobState.PAUSED, current_step=step.id)
                self.store.save_manifest(ctx.manifest)
                return self.store.save_job(job)
            if job.get("cancel_requested"):
                job["state"] = JobState.CANCELLED
                job["current_step"] = None
                self.store.save_job(job)
                self.store.append_event(Event(now_iso(), job_id, "user", "job.cancelled"))
                return job
            if executed >= max_steps:
                break

            # ---- 闸门：已有决议则应用后继续；统计/报告闸门被拒则停住不往前走
            if step.gate:
                review = self.store.load_review(job_id, step.gate)
                if review and review.decision != "pending":
                    if review.decision == "reject" and (step.gate in BLOCKING_GATES or (review.applied or {}).get("pause_after_reject")):
                        job["state"] = JobState.AWAITING_REVIEW
                        job["current_step"] = step.id
                        self.store.save_job(job)
                        self.store.append_event(Event(
                            now_iso(), job_id, "system", "gate.rejected_block",
                            step.gate,
                            {"note": "闸门被拒绝：不产生获批结果；修改规格后将自动重开闸门并重算"}))
                        return job
                    patched = (step.gate == "stats_decisions"
                               and bool((review.applied or {}).get("spec_patch")))
                    self._apply_review(ctx, step.gate, review)
                    if not patched:
                        # 带规格补丁时不标记完成：让执行器用新规格重跑本步骤
                        job["completed_steps"].append(step.id)
                    job["state"] = JobState.RUNNING
                    self.store.save_job(job)
                    if not patched:
                        executed += 1
                        continue

            # ---- 执行步骤
            job["state"] = JobState.RUNNING
            job["current_step"] = step.id
            self.store.save_job(job)
            self.store.append_event(Event(now_iso(), job_id, "pipeline", "step.started", step.id))
            fn = STEP_REGISTRY.get(step.name)
            if fn is None:
                job["state"] = JobState.FAILED
                job["error"] = tr("未知步骤：{name}", name=step.name, lang=SOURCE_LANG)
                self.store.save_job(job)
                return job
            try:
                with source_language_scope():
                    detail = fn(ctx) or {}
            except Exception as exc:
                job["state"] = JobState.FAILED
                job["error"] = f"{step.id}/{step.name}: {type(exc).__name__}: {exc}"
                self.store.save_job(job)
                self.store.append_event(Event(now_iso(), job_id, "pipeline", "step.failed",
                                              step.id, {"error": job["error"],
                                                        "traceback": traceback.format_exc()[-2000:]}))
                self.store.save_manifest(ctx.manifest)
                return job

            job["active_artifacts"] = self.store.load_job(job_id).get("active_artifacts", {})
            if detail.get("pending_design"):
                job.update(state=JobState.AWAITING_REVIEW, delivery={
                    "erp": any(a.kind == "evoked" for a in ctx.manifest.artifacts),
                    "inference": "pending" if detail.get("pending_kind") != "contrast" else "not_requested",
                    "pending_kind": detail.get("pending_kind", "inference"),
                    "reason": detail["pending_design"]})
                self.store.append_event(Event(now_iso(), job_id, "pipeline", "stats.pending",
                                              step.id, detail))
                self.store.save_manifest(ctx.manifest)
                return self.store.save_job(job)
            job["completed_steps"].append(step.id)
            self.store.append_event(Event(now_iso(), job_id, "pipeline", "step.finished",
                                          step.id, {"detail": _jsonable(detail)}))
            self.store.save_manifest(ctx.manifest)
            self.store.save_job(job)
            executed += 1

            # ---- 闸门：尚无决议则创建提案并暂停
            if step.gate:
                existing = self.store.load_review(job_id, step.gate)
                if not existing or existing.decision == "pending":
                    review = self._make_review(ctx, step)
                    self.store.save_review(review)
                    from ..application.sessions import publish_review
                    publish_review(self.store, plan, review)
                    from ..runtime.automation import apply as apply_policy
                    if apply_policy(self, plan.parsed.get("session_id"), review):
                        self._apply_review(ctx, step.gate, self.store.load_review(job_id, step.gate))
                        job = self.store.load_job(job_id)
                        ctx.manifest = self.store.load_manifest(job_id)
                        continue
                    self.store.append_event(Event(now_iso(), job_id, "agent", "gate.awaiting",
                                                  step.gate, {"proposal": review.proposal}))
                    job["state"] = JobState.AWAITING_REVIEW
                    job["current_step"] = step.id
                    self.store.save_job(job)
                    self.store.save_manifest(ctx.manifest)
                    return job

            if stopped_at(f"after_step:{job_id}:{step.id}"):
                job["state"] = JobState.PAUSED
                return self.store.save_job(job)

        remaining = next((step for step in plan.steps if step.id not in job["completed_steps"]), None)
        if remaining is not None:
            job["state"] = JobState.RUNNING
            job["current_step"] = remaining.id
            self.store.save_job(job)
            return job

        job["state"] = JobState.COMPLETED
        if plan.parsed.get("guided"):
            job["delivery"] = {"erp": any(a.kind == "evoked" for a in ctx.manifest.artifacts),
                               "inference": "not_requested"}
        job["current_step"] = None
        ctx.manifest.trace.plan_hash = plan.plan_hash
        ctx.manifest.trace.config_hash = object_hash(config)
        im = self.store.load_input_manifest(job_id) or {}
        if im.get("records"):
            ctx.manifest.trace.input_hash = object_hash(
                [(r.get("name"), r.get("sha256")) for r in im["records"]])
        if ctx.spec:
            ctx.manifest.trace.spec_hash = ctx.spec.spec_hash
        ctx.manifest.trace.warnings = list(dict.fromkeys(ctx.warnings))
        reviewed = [r.review_id for r in self.store.load_reviews(job_id) if r.decision != "pending"]
        for cached in ctx.manifest.artifacts:
            if cached.kind=="raw" and cached.step=="reuse_clean_raw":
                receipt=cached.meta
                reviewed.extend(receipt[k]["review_id"] for k in ("review_intake","review_ica") if isinstance(receipt.get(k), dict) and receipt[k].get("review_id"))
                ctx.state["removed_components"]=receipt["review_ica"]["applied"].get("remove",receipt["review_ica"]["proposal"].get("remove",[]))
        reviewed.extend(a.meta["epoch_review"] for a in ctx.manifest.artifacts if a.step == "reuse_reviewed_epochs")
        ctx.manifest.trace.decisions = reviewed
        ctx.manifest.trace.removed_components = list(ctx.state.get("removed_components", []))
        self.store.save_manifest(ctx.manifest)
        self.store.append_event(Event(now_iso(), job_id, "system", "job.completed",
                                      detail={"artifacts": len(ctx.manifest.artifacts)}))
        self.store.save_job(job)
        if plan.parsed.get("forked_from") and plan.parsed.get("compare_after"):
            from ..application.derive import compare_runs
            try:
                with source_language_scope():
                    result = compare_runs(self.store,plan.parsed["forked_from"],job_id)
                self.store._write_json(ctx.path("version_comparison.json"),result)
                ctx.add_artifact("comparison","version_comparison.json","compare_runs")
                self.store.save_manifest(ctx.manifest)
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                self.store.append_event(Event(now_iso(),job_id,"system","comparison.unavailable",detail={"reason":str(exc)}))
        return job

    # ------------------------------------------------------------ 闸门
    def run_to_next_gate(self, job_id):
        return self.run(job_id)

    def _make_review(self, ctx: Context, step: PlanStep) -> ReviewDecision:
        gate = step.gate or step.id
        proposal: dict[str, Any] = {}
        evidence: dict[str, Any] = {}
        if gate == "review_intake":
            proposal = ctx.state["intake"]
            evidence = {"path": "input_evidence.json"}
        elif gate == "review_autoreject":
            proposal = ctx.state["ar_review"]
            evidence = {"index_base": 0, "epochs_id": proposal["epochs_id"]}
        elif gate == "review_epochs":
            slots = ctx.store.load_job(ctx.job_id).get("active_artifacts", {})
            proposal, evidence = epoch_review_details(ctx.manifest, slots, ctx.config)
        elif gate == "review_ica":
            metrics = ctx.state.get("ica_metrics", [])
            selected = ctx.state.get("ica_propose")
            if selected is None:
                selected = [m["component"] for m in metrics if m["flagged"]]
            ica_cfg = ctx.config.get("ica") or {}
            proposal = {
                "action": "remove_components",
                "remove": list(selected),
                "suggested_remove": list(selected),
                "keep": [m["component"] for m in metrics if m["component"] not in set(selected)],
            }
            evidence = {
                "fit_artifact": ctx.store.active_id(ctx.job_id, "ica_fit"),
                "threshold": ctx.state.get("ica_threshold"),
                "components": metrics,
                "detector": ctx.state.get("ica_detector", "rule_based"),
                "method": ica_cfg.get("method", "fastica"),
                "requested_n_components": ica_cfg.get("n_components", 15),
                "actual_n_components": int(ctx.state.get("ica_n_components") or len(metrics)),
                "iclabel_thresholds": dict(ica_cfg.get("iclabel_thresholds") or {}),
                "rule": ("已配置检测器的建议，保留人工复核" if ctx.state.get("ica_detector") not in (None,"rule_based","rule","heuristic")
                         else tr("结合眼电相关与频谱证据，单独高峰度仅提示复核")),
            }
        elif gate == "review_eog":
            proposal = ctx.state["eog_review"]
            evidence = {"compare_figure": proposal["compare_figure"], "rule": tr("对照处理前后波形")}
        elif gate == "review_wide_stats":
            proposal = ctx.state["wide_design"]
            evidence = {"path": "wide/design.json"}
        elif gate == "stats_decisions":
            spec = ctx.spec
            proposal = {
                "action": "approve_analysis_plan",
                "model": spec.model if spec else None,
                "correction": spec.correction if spec else None,
                "fdr": spec.fdr_family if spec else None,
                "prespecified": spec.prespecified if spec else [],
            }
            evidence = {"spec_hash": spec.spec_hash if spec else None}
            if ctx.config.get("study_report"):
                proposal["protocol"] = ctx.config["study_report"]
                evidence.update(protocol_hash=object_hash(ctx.config["study_report"]), epochs_id=ctx.store.active_id(ctx.job_id,"epochs"))
        elif gate == "report_final":
            from ..report.batch import report_inputs
            from ..report.bundle import ReportBundle

            proposal = {"action": "sign_off", "status": "draft"}
            evidence["report_files"] = {a.path: a.sha256 for a in ctx.manifest.artifacts
                                        if a.step == "report" and not a.meta.get("superseded")}
            evidence["render_inputs"] = report_inputs(ReportBundle.load(ctx.work / "report_bundle.json"))
        else:
            proposal = {"action": gate}
        return ReviewDecision(
            review_id=new_id("REV"),
            job_id=ctx.job_id,
            gate=gate,
            subject=ctx.plan.input_root,
            proposed_by="agent",
            proposal=proposal,
            evidence=evidence,
            decision="pending",
        )

    def confirm_intake(self, job_id: str, decision: dict, *, actor: str = "user", note: str = "") -> None:
        import json
        from .intake import validate
        from ..core.objects import sha256_file
        review = self.store.load_review(job_id, "review_intake")
        if not review:
            raise ValueError(tr("当前任务没有输入复核"))
        path = self.store.job_dir(job_id) / "work" / "input_evidence.json"
        evidence = json.loads(path.read_text(encoding="utf-8"))
        plan_obj = self.store.load_plan(job_id)
        needs_epochs = any(s.name == "build_epochs" for s in (plan_obj.steps or []))
        validate(decision, evidence, allow_continuous=not needs_epochs)
        required = (self.store.load_config(job_id) or {}).get("require_event_semantics")
        if required and needs_epochs and decision.get("source") != "continuous" and not (decision.get("conditions") or decision.get("rules")):
            raise ValueError("missing_event_semantics")
        job = self.store.load_job(job_id)
        config = self.store.load_config(job_id) or {}
        if review.decision != "pending":
            if job["state"] == JobState.RUNNING:
                raise ValueError(tr("请等待执行暂停后再修改输入口径"))
            plan = self.store.load_plan(job_id)
            old = config.get("confirmed_intake") or {}
            mapping_only = (old and all(old.get(k, []) == decision.get(k, [])
                                       for k in ("rename", "drop", "bad_intervals_s"))
                            and any(s.name == "build_epochs" and s.id in job["completed_steps"]
                                    for s in plan.steps))
            if old == decision:
                return
            start = next(i for i, step in enumerate(plan.steps)
                         if step.name == ("build_epochs" if mapping_only else "preprocess"))
            job["completed_steps"] = [s.id for s in plan.steps[:start]
                                      if s.id in job["completed_steps"]]
            if mapping_only:
                job.get("active_artifacts", {}).pop("epochs", None)
            else:
                job.pop("active_artifacts", None)
            job.pop("delivery", None)
            manifest = self.store.load_manifest(job_id)
            for artifact in manifest.artifacts:
                if artifact.kind != "event_evidence" and (
                        not mapping_only or artifact.step not in {"preprocess", "ica", "apply_ica"}):
                    artifact.meta["superseded"] = True
            self.store.save_manifest(manifest)
            for step in plan.steps[start:]:
                if step.gate:
                    (self.store.job_dir(job_id) / "review" / f"{step.gate}.json").unlink(missing_ok=True)
            job["state"] = JobState.CREATED
            self.store.save_job(job)
            review = ReviewDecision(new_id("REV"), job_id, "review_intake", review.subject,
                                    actor, review.proposal, review.evidence)
        if decision.get("contrast"):
            config["contrast"] = {**(config.get("contrast") or {}), **decision["contrast"]}
        elif (config.get("confirmed_intake") or {}).get("contrast"):
            config.pop("contrast", None)
        config.update(confirmed_intake=decision, input_evidence_sha256=sha256_file(path))
        self.store.save_config(job_id, config)
        review.decide("modify", actor, note, applied=decision)
        self.store.save_review(review)
        self.store.append_event(Event(now_iso(), job_id, actor, "intake.confirmed", review.review_id,
                                      {"config_hash": object_hash(config), "applied": decision, "review_level": "human_verified"}))

    def confirm_identity(self, job_id: str, identity: dict) -> dict:
        from ..core.identity import normalize_identity, record_evidence
        import json

        normalized = normalize_identity(identity)
        if self.store.load_job(job_id)["state"] == JobState.RUNNING:
            raise ValueError(tr("请等待当前执行暂停后再确认身份"))
        config = self.store.load_config(job_id) or {}
        path = self.store.job_dir(job_id) / "work" / "input_evidence.json"
        records = (self.store.load_input_manifest(job_id) or {}).get("records") or []
        if path.is_file() and records:
            record = records[0]
            config["record_evidence"] = record_evidence(
                Path(record["path"]), record["sha256"], json.loads(path.read_text(encoding="utf-8")))
        config["identity"] = normalized
        self.store.save_config(job_id, config)
        self.store.append_event(Event(now_iso(), job_id, "user", "identity.confirmed", detail=normalized))
        return normalized

    def _review_epoch_slot(self, jid, slot, source_id, selection, manifest):
        from ..core.objects import Artifact, sha256_file
        import mne
        current_id = self.store.active_id(jid, slot)
        current = manifest.get(current_id)
        source = manifest.get(source_id)
        if not current or not source:
            raise ValueError("stale_epoch_card")
        if not selection.get("rejected_uids") and not selection.get("rejected_indices") and source_id == current_id:
            return current, {"rejected_uids":[], "rejected_indices":[]}
        root = self.store.job_dir(jid) / "work"
        before = mne.read_epochs(root/source.path, preload=False, verbose=False)
        uids = list(before.metadata["eh_event_uid"]) if before.metadata is not None and "eh_event_uid" in before.metadata else []
        indices = set(selection.get("rejected_indices", []))
        wanted = set(selection.get("rejected_uids", []))
        if any(type(idx) is not int or not 0 <= idx < len(before) for idx in indices) or wanted - set(uids):
            raise ValueError("unknown_epoch_selection")
        indices.update(i for i, uid in enumerate(uids) if uid in wanted)
        wanted.update(uids[i] for i in indices if uids)
        after = mne.read_epochs(root/current.path, preload=True, verbose=False)
        if current_id != source_id:
            if source_id not in current.parents:
                raise ValueError("stale_epoch_card")
            surviving = set(after.selection.tolist())
            already_removed = {i for i, original in enumerate(before.selection) if original not in surviving}
            indices |= already_removed
            wanted.update(uids[i] for i in already_removed if uids)
        physical = {int(before.selection[i]) for i in indices}
        positions = [i for i, idx in enumerate(after.selection) if int(idx) in physical]
        receipt = {"rejected_indices":sorted(indices), "rejected_uids":sorted(wanted)}
        if not positions:
            return current, receipt
        if len(positions) >= len(after):
            raise ValueError("empty_epochs")
        after.drop(positions, reason="USER")
        rel = f"versions/{new_id('EP')}-epo.fif"
        path = root/rel
        path.parent.mkdir(exist_ok=True)
        after.save(path, overwrite=False, verbose=False)
        art = Artifact(new_id("ART"), "epochs", rel, sha256_file(path), "review_epochs", parents=[current_id],
                       meta={**current.meta, **receipt, "n_epochs": len(after),
                             "suggested_rejected_indices": [], "suggested_rejected_uids": []})
        manifest.add(art)
        return art, receipt

    def confirm_epochs(self, job_id: str, *, actor: str = "user", note: str = "", selections=None, policy_id=None) -> None:
        review = self.store.load_review(job_id, "review_epochs")
        if not review or review.decision != "pending":
            raise ValueError(tr("没有待确认的分段复核"))
        from ..control.context import project
        edits = dict(selections or {})
        manifest = self.store.load_manifest(job_id)
        branches = review.evidence.get("branch_artifacts", {})
        main = review.evidence.get("artifact_id") or self.store.active_id(job_id,"epochs")
        if set(edits.get("branches", {})) - set(branches):
            raise ValueError("unknown_epoch_branch")
        updates = {}
        if branches:
            applied = {"branches":{}}
            for branch, aid in branches.items():
                slot = "epochs:"+branch
                specific = edits.get("branches",{}).get(branch, edits if aid == main else {})
                art, detail = self._review_epoch_slot(job_id,slot,aid,specific,manifest)
                updates[slot] = art
                applied["branches"][branch] = {**detail,"artifact_id":art.artifact_id}
                if aid == main:
                    updates["epochs"] = art
                    applied.update(detail)
        elif main:
            art, applied = self._review_epoch_slot(job_id,"epochs",main,edits,manifest)
            updates["epochs"] = art
        else:
            applied = {}
        self.store.save_manifest(manifest)
        job = self.store.load_job(job_id)
        for slot,art in updates.items():
            job.setdefault("active_artifacts",{})[slot] = {"id":art.artifact_id, "path":art.path}
        self.store.save_job(job)
        snapshot = project(self.store,job_id)[0]
        review.decide("accept", actor, note, applied={**applied, **({"review_level":"policy_automated", "policy_id":policy_id} if policy_id else {"review_level":"human_verified"}), "artifact_id":snapshot["refs"]["epochs_id"], "control_binding":snapshot["binding"]})
        self.store.save_review(review)
        self.store.append_event(Event(now_iso(),job_id,actor,"epochs.confirmed",review.review_id,review.applied))

    def _apply_review(self, ctx: Context, gate: str, review: ReviewDecision,
                      reconstruct: bool = False) -> None:
        if gate == "review_ica":
            if review.decision in ("accept", "modify"):
                # applied 里显式给了 remove（包括空列表）必须原样保留：
                # "我决定一个都不删"是有效决定，不能回落到建议列表
                remove = review.applied.get("remove")
                if remove is None:
                    remove = review.proposal.get("remove") or []
                ctx.state["removed_components"] = [int(x) for x in remove]
            else:
                ctx.state["removed_components"] = []
        elif gate == "stats_decisions":
            # 规格补丁只在首次决议时应用；重建上下文时重复应用会造成版本漂移
            if reconstruct:
                return
            patch = review.applied.get("spec_patch") or {}
            if patch and ctx.spec is not None and not ctx.spec.is_frozen:
                if ctx.state.get("_stats_patch_applied") == review.review_id:
                    return
                ctx.state["_stats_patch_applied"] = review.review_id
                for k, v in patch.items():
                    if hasattr(ctx.spec, k):
                        setattr(ctx.spec, k, v)
                ctx.spec.touch()
                self.store.save_spec(ctx.job_id, ctx.spec)

    # ------------------------------------------------------------ 规格变更
    def reset_stats_gate(self, job_id: str, reason: str = "spec updated") -> dict:
        """规格新版本保存后调用：重开统计闸门、失效统计及其下游步骤。

        已完成步骤不删产物（旧产物留在 manifest 里可追溯），只把步骤从
        completed_steps 摘掉，下次 run 用新规格重算；旧闸门决议作废，
        生成指向新 spec_hash 的新提案（旧决定保留在事件日志里）。
        """
        plan = self.store.load_plan(job_id)
        gate_idx = next((i for i, s in enumerate(plan.steps) if s.gate == "stats_decisions"), None)
        if gate_idx is None:
            return self.store.load_job(job_id)
        job = self.store.load_job(job_id)
        completed = job.get("completed_steps") or []
        drop_ids = {s.id for s in plan.steps[gate_idx:]}
        dropped = sorted(drop_ids & set(completed))
        job["completed_steps"] = [s for s in completed if s not in drop_ids]
        if dropped:
            job["state"] = JobState.RUNNING
            job["current_step"] = None
            job["error"] = None
            self.store.save_job(job)

        spec = self.store.load_spec(job_id)
        review = ReviewDecision(
            review_id=new_id("REV"),
            job_id=job_id,
            gate="stats_decisions",
            subject=plan.input_root,
            proposed_by="agent",
            proposal={
                "action": "approve_analysis_plan",
                "model": spec.model if spec else None,
                "correction": spec.correction if spec else None,
                "fdr": spec.fdr_family if spec else None,
                "prespecified": spec.prespecified if spec else [],
            },
            evidence={"spec_hash": spec.spec_hash if spec else None},
            decision="pending",
        )
        self.store.save_review(review)
        self.store.append_event(Event(
            now_iso(), job_id, "system", "gate.reopened", "stats_decisions",
            {"reason": reason, "dropped_steps": dropped, "new_review": review.review_id}))
        return job

    def reopen_gate(self, job_id: str, gate: str, reason: str = "user 请求重新复核") -> dict:
        """重开一个已决闸门：该步骤及下游失效，生成指向当前状态的新提案。

        与 reset_stats_gate 的区别：不要求规格变化；用于签署被拒后重签、
        统计复核被拒后不修改规格直接重看等场景。旧决定保留在事件日志。
        """
        plan = self.store.load_plan(job_id)
        gate_idx = next((i for i, s in enumerate(plan.steps) if s.gate == gate), None)
        if gate_idx is None:
            return self.store.load_job(job_id)
        job = self.store.load_job(job_id)
        drop_ids = {s.id for s in plan.steps[gate_idx:]}
        dropped = sorted(drop_ids & set(job.get("completed_steps") or []))
        job["completed_steps"] = [s for s in job["completed_steps"] if s not in drop_ids]
        job["state"] = JobState.RUNNING
        job["current_step"] = None
        job["error"] = None
        self.store.save_job(job)

        spec = self.store.load_spec(job_id)
        proposal: dict[str, Any] = {"action": gate}
        if gate == "review_ica":
            metrics = []  # 重建时无内存 ICA 指标；建议列表由 step_ica 重跑后给出
            proposal = {"action": "remove_components", "remove": [], "keep": []}
        elif gate == "stats_decisions":
            proposal = {
                "action": "approve_analysis_plan",
                "model": spec.model if spec else None,
                "correction": spec.correction if spec else None,
                "fdr": spec.fdr_family if spec else None,
                "prespecified": spec.prespecified if spec else [],
            }
        elif gate == "report_final":
            proposal = {"action": "sign_off", "status": "draft"}
        review = ReviewDecision(
            review_id=new_id("REV"), job_id=job_id, gate=gate,
            subject=plan.input_root, proposed_by="agent", proposal=proposal,
            evidence={"spec_hash": spec.spec_hash if spec else None}, decision="pending")
        self.store.save_review(review)
        self.store.append_event(Event(now_iso(), job_id, "system", "gate.reopened", gate,
                                      {"reason": reason, "dropped_steps": dropped,
                                       "new_review": review.review_id}))
        return job

    def undo_ica_removal(self, job_id: str, *, reason: str = "撤销剔除 / 重新选择成分") -> dict:
        """在不重算 ICA 分解的前提下，回退 apply_ica 并重开 review_ica 审签闸门。"""
        plan = self.store.load_plan(job_id)
        job = self.store.load_job(job_id)
        manifest = self.store.load_manifest(job_id)
        pre_raw = next(
            (a for a in reversed(manifest.artifacts) if a.kind == "raw" and a.step != "apply_ica"),
            None,
        )
        has_fit = any(a.kind == "ica_fit" for a in manifest.artifacts)
        if pre_raw is None or not has_fit:
            raise ValueError(tr("当前任务缺少应用 ICA 前的连续波或 ICA 分解结果，无法撤销剔除。"))
        apply_idx = next((i for i, s in enumerate(plan.steps) if s.name == "apply_ica"), None)
        if apply_idx is None:
            raise ValueError(tr("当前计划不包含 apply_ica 步骤。"))
        drop_steps = plan.steps[apply_idx:]
        drop_ids = {s.id for s in drop_steps}
        drop_names = {s.name for s in drop_steps}
        changed_manifest = False
        for art in manifest.artifacts:
            if art.artifact_id == pre_raw.artifact_id:
                if art.meta.pop("superseded", None) is not None:
                    changed_manifest = True
            elif art.step in drop_names or art.kind in {"epochs", "evoked", "metrics", "stats", "report", "feature", "comparison", "dl_tensor"}:
                if not art.meta.get("superseded"):
                    art.meta["superseded"] = True
                    changed_manifest = True
        if changed_manifest:
            self.store.save_manifest(manifest)
        self.store.activate(job_id, "raw", pre_raw)
        job = self.store.load_job(job_id)
        active = job.get("active_artifacts") or {}
        # Clear main downstream slots AND every branch slot (e.g. epochs:long, epochs:short)
        stale_slots = [
            slot for slot in list(active.keys())
            if slot in {"epochs", "evoked", "metrics", "stats", "report", "dl_tensor"}
            or slot.startswith("epochs:")
            or slot.startswith("evoked:")
        ]
        for slot in stale_slots:
            active.pop(slot, None)
        job["completed_steps"] = [s for s in (job.get("completed_steps") or []) if s not in drop_ids]
        job["state"] = JobState.AWAITING_REVIEW
        job["current_step"] = None
        job["error"] = None
        self.store.save_job(job)

        # Invalidate downstream gate approvals (archive for audit trail, never reuse stale approvals!)
        dropped_gates = [s.gate for s in drop_steps if s.gate and s.gate != "review_ica"]
        review_dir = self.store.job_dir(job_id) / "review"
        archive_dir = review_dir / "archive"
        for dgate in dropped_gates:
            p = review_dir / f"{dgate}.json"
            if p.exists():
                archive_dir.mkdir(parents=True, exist_ok=True)
                prev_down = self.store.load_review(job_id, dgate)
                arch_name = f"{prev_down.review_id}_{dgate}.json" if prev_down else f"archived_{dgate}.json"
                p.replace(archive_dir / arch_name)

        prev_rev = self.store.load_review(job_id, "review_ica")
        prev_prop = dict((prev_rev.proposal if prev_rev else None) or {"action": "remove_components", "remove": [], "keep": []})
        prev_ev = dict((prev_rev.evidence if prev_rev else None) or {})
        orig_suggested = list(prev_prop.get("suggested_remove") if prev_prop.get("suggested_remove") is not None else prev_prop.get("remove", []))
        if prev_rev and prev_rev.decision in {"accept", "modify"} and isinstance(prev_rev.applied, dict) and "remove" in prev_rev.applied:
            last_removed = [int(x) for x in prev_rev.applied.get("remove") or []]
        else:
            last_removed = list(orig_suggested)
        all_ics = [int(m["component"]) for m in (prev_ev.get("components") or []) if "component" in m]
        prev_prop["suggested_remove"] = orig_suggested
        prev_prop["last_removed"] = last_removed
        prev_prop["remove"] = last_removed
        if all_ics:
            prev_prop["keep"] = [c for c in all_ics if c not in set(last_removed)]
        review = ReviewDecision(
            review_id=new_id("REV"),
            job_id=job_id,
            gate="review_ica",
            subject=plan.input_root,
            proposed_by="user",
            proposal=prev_prop,
            evidence=prev_ev,
            decision="pending",
        )
        self.store.save_review(review)
        try:
            from ..application.sessions import publish_review

            publish_review(self.store, plan, review)
        except Exception:
            pass
        self.store.append_event(Event(
            now_iso(), job_id, "user", "gate.reopened", "review_ica",
            {
                "reason": reason,
                "restored_raw": pre_raw.artifact_id,
                "new_review": review.review_id,
                "cleared_slots": stale_slots,
                "invalidated_gates": dropped_gates,
                "last_removed": last_removed,
            },
        ))
        return job

    def request_cancel(self, job_id: str) -> dict:
        job = self.store.load_job(job_id)
        if job["state"] == JobState.RUNNING:
            job["cancel_requested"] = True
        elif job["state"] not in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
            job["state"] = JobState.CANCELLED
            job["current_step"] = None
        self.store.save_job(job)
        return job

    # ------------------------------------------------------------ 配置
    def _build_config(self, plan: Plan) -> dict:
        prof = self.profiles.get(plan.profile_id, self.profiles["erp_default"])
        parsed = plan.parsed or {}
        # All callers use the same four-layer resolver.  The processing profile
        # remains the system base; paradigm, institution/batch and run values
        # are optional and are retained in the frozen effective configuration.
        report_default = load_json(Path(__file__).parents[1] / "config" / "presets" / "report_default.json")
        system = deep_merge({"reference_stage":"pre_ica"}, deep_merge(prof.values, {"report": report_default}))
        config = resolve_config(
            system_default=system,
            paradigm_preset=parsed.get("paradigm_preset") or {},
            institution_batch=parsed.get("institution_config") or parsed.get("batch_config") or {},
            run_override=parsed.get("config_overrides") or {},
            profile_id=prof.profile_id,
        )
        config["plan_hash"] = plan.plan_hash
        config["report_default"] = report_default
        self.store.save_config(plan.job_id, config)
        return config


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def create_job(store: JobStore, plan: Plan, spec: AnalysisSpec | None = None) -> dict:
    job = store.create_job(plan)
    if spec is not None:
        store.save_spec(plan.job_id, spec)
    return job
