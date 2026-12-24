# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Persistent fork proposal, reviewed against the exact job shown on the card."""

from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import QFrame, QVBoxLayout, QPushButton, QHBoxLayout, QCheckBox
from ..i18n import N_, get_lang, tr
from .i18n_qt import install as install_i18n
from ..core.objects import new_id, object_hash
from ..application.derive import fork_cohort_with_patch, fork_run_with_patch, INVALIDATE_FROM


def stamp(store, jid):
    return object_hash(store.load_config(jid)),object_hash([store.load_job(jid),[r.to_dict() for r in store.load_reviews(jid)],store.load_plan(jid).plan_hash])


def propose(w, sid, msg, turn, text, *, target_store=None, origin_view_spec=None):
    from ..core.addressing import freeze_card_envelope, make_view_spec

    jid = turn["base"]
    base_store = target_store or (w._store_for(jid) if hasattr(w, "_store_for") else w.store)
    config, state = stamp(base_store, jid)
    patch = turn["patch"]
    gates = set().union(
        *(INVALIDATE_FROM.get(k, INVALIDATE_FROM["filter"])[1] for k in patch)
    )
    if any(s.name == "detect_epoch_artifacts" for s in base_store.load_plan(jid).steps):
        gates.add("review_autoreject")
    golden_store = getattr(w, "golden_store", None)
    source_kind = (
        "golden"
        if golden_store is not None and base_store.root.resolve() == golden_store.root.resolve()
        else "workspace"
    )
    subject_id = str(turn.get("subject_id") or getattr(w, "golden_member", None) or "")
    envelope = freeze_card_envelope(
        origin_session_id=sid,
        origin_message_id=msg["message_id"],
        origin_job_id=jid,
        origin_source_kind=source_kind,
        origin_store_root=base_store.root,
        origin_subject_id=subject_id,
        origin_branch=str((patch.get("erp") or {}).get("aggregator") or "mean"),
        view_spec=origin_view_spec or turn.get("view_spec") or make_view_spec(channel="Pz"),
    )
    payload = dict(
        proposal_id=new_id("PR"),
        base_job_id=jid,
        base_config_hash=config,
        base_state=state,
        changes=turn["changes"],
        patch=patch,
        compare=turn["compare"],
        reason=text,
        restart_from=(
            "build_epochs"
            if "epoch" in patch
            else "compute_erp" if "erp" in patch
            else "ica_review" if set(patch) == {"ica"} else "preprocess"
        ),
        invalidated_gates=sorted(gates.intersection(base_store.load_plan(jid).gates)),
        trigger_message_id=msg["message_id"],
        origin_session_id=sid,
        origin_source_kind=source_kind,
        origin_store_root=str(base_store.root.resolve()),
        origin_subject_id=subject_id,
        origin_envelope=envelope,
        view_spec=envelope["view_spec"],
        status="pending",
        derived_job_id=None,
    )
    sessions = w.workspace.sessions
    agent = sessions.add_message(sid, "agent", "核对派生参数", kind="patch_proposal")
    sessions.update_message(sid, agent["message_id"], proposal=payload)
    return payload


def resolve(w, sid, mid, accept, reuse):
    from ..application.erp_core_demo import clone_golden_member_to_personal_job
    from ..control.dispatcher import claim_proposal, mark_proposal_state
    from ..core.addressing import resolve_store_for_spec
    from ..core.objects import object_hash as _oh

    sessions = w.workspace.sessions
    guard = QLockFile(str(sessions.root / sid / (mid + ".lock")))
    if not guard.tryLock(0):
        raise ValueError(tr("此提案正在处理"))
    try:
        session = sessions.get(sid)
        p = next(m["proposal"] for m in session["messages"] if m["message_id"] == mid)
        if p["status"] != "pending":
            return None
        linked = next(
            (r for r in session["runs"] if r.get("trigger_message_id") == mid), None
        )
        if linked:
            p.update(status="accepted", derived_job_id=linked["job_id"])
            sessions.update_message(sid, mid, proposal=p)
            return None
        if not accept:
            p.update(status="cancelled")
            sessions.update_message(sid, mid, proposal=p)
            return None

        jid = p["base_job_id"]
        origin_store = resolve_store_for_spec(
            {
                "source_kind": p.get("origin_source_kind", "workspace"),
                "store_root": p.get("origin_store_root", ""),
                "job_id": jid,
            },
            w.store,
            getattr(w, "golden_store", None),
        )
        cur_cfg, cur_state = stamp(origin_store, jid)
        if (cur_cfg, cur_state) != (p["base_config_hash"], p["base_state"]):
            raise ValueError(tr("基准状态已变更或尚未选中，请重新核对"))

        claim = claim_proposal(
            w.workspace,
            {
                "proposal_id": p["proposal_id"],
                "session_id": sid,
                "message_id": mid,
                "source_kind": p.get("origin_source_kind", "workspace"),
                "source_store_root": str(origin_store.root.resolve()),
                "base_job_id": jid,
                "target_store_root": str(w.store.root.resolve()),
                "parent_hash": _oh([cur_cfg, cur_state]),
                "payload": {"patch": p["patch"], "view_spec": p.get("view_spec")},
            },
        )
        if claim["already_claimed"]:
            if w.store.exists(claim["derived_job_id"]):
                p.update(status="accepted", derived_job_id=claim["derived_job_id"])
                sessions.update_message(sid, mid, proposal=p)
            return None

        fork_base_id = jid
        if p.get("origin_source_kind") == "golden":
            cloned = clone_golden_member_to_personal_job(
                origin_store,
                jid,
                w.workspace,
                sid,
                subject_id=p.get("origin_subject_id") or "",
                reason=p.get("reason") or "",
            )
            fork_base_id = cloned["job_id"]

        if p.get("scope") == "cohort" and p.get("origin_source_kind", "workspace") != "golden":
            cres = fork_cohort_with_patch(
                w.workspace,
                sid,
                p["patch"],
                reason=p["reason"],
                reuse=reuse,
                compare_after=p["compare"],
                activate=True,
                trigger_message_id=mid,
            )
            derived_ids = [r["job_id"] for r in (cres.get("runs") or [])]
            mark_proposal_state(w.store, p["proposal_id"], "running")
            p.update(
                status="accepted",
                derived_job_id=derived_ids[0] if derived_ids else None,
                derived_job_ids=derived_ids,
                cohort_id=cres.get("cohort_id"),
            )
            sessions.update_message(sid, mid, proposal=p)
            return p["derived_job_id"]

        result = fork_run_with_patch(
            w.workspace,
            sid,
            fork_base_id,
            p["patch"],
            reason=p["reason"],
            reuse=reuse,
            compare_after=p["compare"],
            trigger_message_id=mid,
            derived_job_id=claim["derived_job_id"],
        )
        mark_proposal_state(w.store, p["proposal_id"], "running")
        p.update(status="accepted", derived_job_id=result["job_id"])
        sessions.update_message(sid, mid, proposal=p)
        return p["derived_job_id"]
    finally:
        guard.unlock()


def widget(w, sid, m):
    from .chat_timeline import label

    frame = QFrame(objectName="runCard")
    v = QVBoxLayout(frame)
    p = m.get("proposal")
    if not p:
        v.addWidget(label(tr("提案未完整保存，请重新提出修改")))
        return frame
    from .chat_timeline import gate_label
    from PySide6.QtWidgets import QLabel
    v.setSpacing(8)
    kicker_txt = (
        tr("整队参数变更   /   保留原 {n} 人方案并新建对照方案", n=int(p.get("cohort_count") or 0))
        if p.get("scope") == "cohort"
        else tr("参数变更   /   {job}", job=p["base_job_id"])
    )
    v.addWidget(QLabel(kicker_txt, objectName="journalKicker"))
    names={"epoch.baseline":N_("ERP 分段基线"),"ica.n_components":N_("ICA 成分数"),"reference_stage":N_("参考时机"),
           "filter.l_freq":N_("带通下限"),"filter.h_freq":N_("带通上限"),"reference_channels":N_("参考电极"),"reference":N_("参考方式"),"record_interpolate":N_("本记录插值电极")}
    def value(k,x):
        if x is None:return tr("未校正") if k=="epoch.baseline" else tr("未指定")
        if k=="epoch.baseline" and isinstance(x,list):return " ～ ".join(f"{v*1000:g}" if v is not None else tr("边界") for v in x)+" ms"
        if k.startswith("filter."):return f"{x:g} Hz"
        if isinstance(x,list):return " / ".join(map(str,x))
        values = {"pre_ica":N_("ICA 前"),"post_ica":N_("ICA 后"),"average":N_("全脑平均"),"linked_mastoids":N_("双侧乳突")}
        return tr(values[str(x)]) if str(x) in values else str(x)  # i18n: dynamic
    for d in p["changes"]:
        k=d["key"]
        name = tr(names[k]) if k in names else k  # i18n: dynamic
        title=label(f"{name}    {value(k,d['before'])}   →   {value(k,d['after'])}",True)
        title.setObjectName("journalHeadline");v.addWidget(title)
    step={"build_epochs":tr("分段", ctx="epoching"),"preprocess":tr("预处理"),"ica_review":tr("ICA 拟合"),
          "compute_erp":tr("计算 ERP")}[p["restart_from"]]
    gates=("、" if get_lang() == "zh-CN" else ", ").join(gate_label(g) for g in p["invalidated_gates"])
    line=label(tr("从{step}起重算    ·    需复核：{gates}", step=step, gates=gates) if gates else tr("从{step}起重算", step=step))
    line.setObjectName("journalMeta");v.addWidget(line)
    if "erp" in p["patch"]:
        v.addWidget(label(tr("按已确认分段重新聚合。原始数据与已通过复核的处理保留在父版本。")))
    if "epoch" in p["patch"]:
        v.addWidget(
            label(
                tr("仅修改 ERP 分段基线。可核验时沿用已签 ICA，否则从原始数据重跑；TFR 基线配置不变。")
            )
        )
    elif "record_interpolate" in p["patch"]:
        v.addWidget(label(tr("仅作用于当前记录，不随课题方案保存。")))
    if "reference_channels" in p["patch"] or "filter" in p["patch"]:
        v.addWidget(label(tr("从预处理起重算，仅新版本需重新复核 ICA 与分段。")))
    if p["status"] != "pending":
        v.addWidget(
            label(
                tr("✓ 已建立 {job}", job=p["derived_job_id"])
                if p["status"] == "accepted"
                else tr("已取消 · 未建立任务")
            )
        )
        return frame
    raw = QCheckBox()
    frame.raw_checkbox = raw
    install_i18n().bind_text(raw, "从原始数据重跑")
    v.addWidget(raw)
    info = label("")
    info.hide()
    v.addWidget(info)
    row = QHBoxLayout()
    v.addLayout(row)

    def finish(accept):
        try:
            jid = resolve(w, sid, m["message_id"], accept, not raw.isChecked())
        except (ValueError, OSError) as exc:
            info.setText(str(exc));info.show()
            return
        updated_prop = (next((msg.get("proposal") for msg in w.workspace.sessions.get(sid).get("messages", []) if msg.get("message_id") == m["message_id"]), None) or {})
        cohort_jids = list(updated_prop.get("derived_job_ids") or [])
        if len(cohort_jids) > 1:
            if w.cur_session == sid:
                w.cur = cohort_jids[0]
                w.refresh()
                if hasattr(w, "batch_resume"):
                    for extra_jid in cohort_jids[1:]:
                        w.batch_resume.enqueue(extra_jid)
                w.run_to_gate()
            return
        if jid and hasattr(w, "dispatch_background_proposal"):
            if w.cur_session == sid:
                w.refresh()
            w.dispatch_background_proposal(sid, m["message_id"], jid)
            return
        if w.cur_session == sid:
            if jid:
                w.cur = jid
            w.refresh()
            if jid:
                w.run_to_gate()

    row.addStretch()
    accept_label = N_("确认新建整队方案") if p.get("scope") == "cohort" else N_("确认建新版")
    for title, accept in ((N_("取消"), False), (accept_label, True)):
        btn = QPushButton(objectName="primary" if accept else "soft")
        install_i18n().bind_text(btn, title)  # i18n: dynamic
        if accept:frame.confirm_button=btn
        btn.clicked.connect(lambda _, a=accept: finish(a))
        row.addWidget(btn)
    return frame
