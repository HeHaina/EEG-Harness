# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Version-bound AutoReject proposals; only a local human decision can apply one."""
from collections import Counter
import json
import numpy as np
from ..core.objects import new_id, sha256_file
from ..i18n import tr
from .strategies import artifact_detector


def condition_retention(store, job_id, evidence_artifact):
    """Resolve exclusions along the active Epochs branch using immutable trial IDs."""
    from mne import read_epochs
    from .overlap_epochs import EVENT_UID_COLUMN, metadata_column

    work = store.job_dir(job_id) / "work"
    evidence_path = work / evidence_artifact.path
    if sha256_file(evidence_path) != evidence_artifact.sha256:
        raise ValueError(tr("分段证据文件校验失败"))
    evidence = json.loads(evidence_path.read_bytes())
    manifest = store.load_manifest(job_id)
    origin, = evidence_artifact.parents
    node = manifest.get(store.active_id(job_id, "epochs"))
    branch = []
    while node and node.artifact_id != origin:
        branch.append(node)
        parents = [manifest.get(parent) for parent in node.parents]
        node = next((parent for parent in parents if parent and parent.kind == "epochs"), None)
    active = {trial["uid"] for trial in evidence["trials"] if trial["uid"]}
    exclusions = {}
    if node:
        for version in reversed(branch):
            path = work / version.path
            if sha256_file(path) != version.sha256:
                raise ValueError(tr("Epochs 文件校验失败"))
            uids = metadata_column(read_epochs(path, preload=False, verbose=False), EVENT_UID_COLUMN)
            if uids is None:
                raise ValueError(tr("此分段版本缺少试次来源标识"))
            kept = set(uids)
            if not kept <= active:
                raise ValueError(tr("此分段版本包含无法追溯的试次"))
            for uid in active - kept:
                exclusions[uid] = {"step": version.step, "artifact_id": version.artifact_id,
                                   "review_id": version.meta.get("review_id")}
            active = kept
    for trial in evidence["trials"]:
        trial["exclusion"] = exclusions.get(trial["uid"])
    for name, stats in evidence["conditions"].items():
        trials = [trial for trial in evidence["trials"] if name in trial["conditions"]]
        dropped = Counter(trial["exclusion"]["step"] for trial in trials if trial["exclusion"])
        stats.update(epoch_dropped=sum(trial["uid"] is None for trial in trials),
                     automatic_dropped=dropped["apply_epoch_repairs"], manual_dropped=dropped["manual_edit"],
                     other_dropped=sum(count for step, count in dropped.items()
                                       if step not in {"apply_epoch_repairs", "manual_edit"}),
                     kept=sum(trial["uid"] in active for trial in trials))
    evidence.update(unique_matched=len(evidence["trials"]), unique_kept=len(active),
                    follows_active_version=bool(node))
    return evidence


def propose(ctx):
    from .steps import _load_job_epochs
    ep, parent = _load_job_epochs(ctx)
    if not parent:
        rel = f"versions/{new_id('EP')}-epo.fif"
        ep.save(ctx.path(rel), fmt="double", verbose=False)
        parent = ctx.add_artifact("epochs", rel, "import_epochs").artifact_id
    if not ctx.store.active_id(ctx.job_id, "epochs"):
        ctx.store.activate(ctx.job_id, "epochs", ctx.manifest.get(parent))
    if ctx.store.active_id(ctx.job_id,"epochs") != parent:
        raise ValueError(tr("stale_input：Epochs 已换版"))
    source = ctx.manifest.get(parent)
    if sha256_file(ctx.path(source.path)) != source.sha256:
        raise ValueError(tr("Epochs 文件校验失败"))
    # Fit the saved object, not a potentially different higher precision in-memory copy.
    import mne
    ep = mne.read_epochs(ctx.path(source.path), preload=True, verbose=False)
    detector = artifact_detector("autoreject")
    payload = detector.detect(epochs=ep).to_dict()
    if ctx.store.active_id(ctx.job_id,"epochs") != parent:
        raise ValueError(tr("stale_input：拟合期间 Epochs 已换版，请重新生成建议"))
    fit_rel = f"versions/{new_id('AR')}-model.h5"
    detector.model.save(str(ctx.path(fit_rel)))
    fit = ctx.add_artifact("autoreject_fit", fit_rel, "detect_epoch_artifacts", parents=[parent])
    payload.update(epochs_id=parent, model_id=fit.artifact_id)
    rel = f"versions/{new_id('AR')}-proposal.json"
    ctx.path(rel).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    art = ctx.add_artifact("review", rel, "detect_epoch_artifacts", parents=[parent, fit.artifact_id])
    ctx.state["ar_review"] = dict(proposal_id=art.artifact_id, epochs_id=parent,
                                  bad_trials=payload["bad_trials"], interpolate=payload["reasons"]["interpolate"])
    return dict(artifact=art.artifact_id, **ctx.state["ar_review"], requires_review=True)


def apply_review(ctx):
    import mne
    rv = ctx.store.load_review(ctx.job_id, "review_autoreject")
    if not rv or rv.decision not in {"accept", "modify", "reject"} or rv.decided_by != "user":
        raise ValueError(tr("需要人工复核 AutoReject 建议"))
    if rv.decision == "reject":
        return {"changed": False}
    def checked(aid):
        art = ctx.manifest.get(aid)
        if not art or sha256_file(ctx.path(art.path)) != art.sha256:
            raise ValueError(tr("AutoReject 输入或建议校验失败"))
        return art
    prop = checked(rv.proposal["proposal_id"])
    latest = next((a for a in reversed(ctx.manifest.artifacts)
                   if a.step == "detect_epoch_artifacts" and a.kind == "review"), None)
    if latest != prop:
        raise ValueError(tr("stale_input：已有更新的 AutoReject 建议"))
    data = json.loads(ctx.path(prop.path).read_text(encoding="utf-8"))
    parent = data["epochs_id"]
    if ctx.store.active_id(ctx.job_id,"epochs") != parent or rv.proposal["epochs_id"] != parent:
        raise ValueError(tr("stale_input：Epochs 已换版，请重新生成建议"))
    src = checked(parent)
    ep = mne.read_epochs(ctx.path(src.path),preload=True,verbose=False)
    selection = rv.applied if rv.decision=="modify" else {
        "bad_trials":data["bad_trials"], "interpolate":data["reasons"]["interpolate"]}
    drop, repairs = selection["bad_trials"], selection["interpolate"]
    if (not isinstance(drop,list) or any(type(i) is not int or i not in data["bad_trials"] for i in drop)
            or not isinstance(repairs,dict) or any(i not in data["reasons"]["interpolate"]
            or not isinstance(chs,list) or not set(chs)<=set(data["reasons"]["interpolate"][i]) for i,chs in repairs.items())):
        raise ValueError(tr("仅可选择本版建议中的试次和通道"))
    if not drop and not any(repairs.values()):
        return {"changed":False}
    if len(set(drop)) == len(ep):
        raise ValueError(tr("不能剔除全部试次"))
    from autoreject import RejectLog, read_auto_reject
    model = read_auto_reject(str(ctx.path(checked(data["model_id"]).path)))
    labels = np.full((len(ep),len(ep.ch_names)),np.nan)
    labels[:,model.picks_] = 0.
    for i,chs in repairs.items():
        for ch in chs:
            labels[int(i),ep.ch_names.index(ch)] = 2.
    log = RejectLog(np.isin(np.arange(len(ep)),drop), labels, ep.ch_names)
    cleaned = model.transform(ep,reject_log=log)
    rel = f"versions/{new_id('EP')}-epo.fif"
    cleaned.save(ctx.path(rel),fmt="double",verbose=False)
    if ctx.store.active_id(ctx.job_id,"epochs") != parent:
        raise ValueError(tr("stale_input：计算期间 Epochs 已换版"))
    art = ctx.add_artifact("epochs",rel,"apply_epoch_repairs",parents=[parent,prop.artifact_id],
                           meta={"review_id":rv.review_id,"bad_trials":drop,"interpolate":repairs})
    ctx.store.activate(ctx.job_id,"epochs",art)
    ctx.state.update(epochs=cleaned,epochs_artifact=art.artifact_id)
    return {"artifact":art.artifact_id,"changed":True,"n_epochs":len(cleaned)}
