# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Only reuse single-file, immutable, reviewed pre-ICA artifacts."""

from ..i18n import tr

import shutil
from pathlib import Path
from ..core.objects import object_hash, sha256_file, new_id


def fingerprint(rec, cfg):
    from ..io.companions import signal_companions
    from ..io.bids import find_bids_companions
    from importlib.metadata import version

    p = Path(rec["path"])
    if (
        not cfg.get("confirmed_intake")
        or not p.is_file()
    ):
        return None
    if p.suffix.lower() not in {".fif", ".bdf", ".edf", ".cdt", ".vhdr", ".set"}:
        return None
    if p.suffix.lower() == ".fif":
        import mne

        with mne.io.read_raw_fif(p, verbose=False) as src:
            if len(src.filenames) != 1:
                return None
    if sha256_file(p) != rec.get("sha256"):
        raise ValueError(tr("原始记录在输入复核后发生变化，请重新登记。"))
    files = set(signal_companions(p)) | set(find_bids_companions(p).values())
    skip = {
        "ica", "provenance", "config_hash", "plan_hash", "epoch", "erp", "contrast", "stats",
        "epoch_qc_uv", "epoch_qc_mode", "resting", "mi", "tfr", "psd", "connectivity",
        "feature_operators", "metric_windows", "requested_deliverables", "downstream_analyses",
        "plot_options",
    }
    return object_hash(
        {
            "schema": 2,
            "pipeline": sha256_file(Path(__file__).with_name("steps.py")),
            "mne": version("mne"),
            "path": str(p.resolve()),
            "input": rec["sha256"],
            "companions": {str(q): sha256_file(q) for q in files if q.is_file()},
            "cfg": {k: v for k, v in cfg.items() if k not in skip},
        }
    )


def verified_parent_intake(ctx):
    """Only credit a prior intake if the frozen raw and its companions still match."""
    store = ctx.store
    base = ctx.plan.parsed['forked_from']
    records = (store.load_input_manifest(base) or {}).get('records', [])
    if len(records) != 1 or Path(ctx.plan.input_root).resolve() != Path(records[0]['path']).resolve():
        return False
    review = store.load_review(base, 'review_intake')
    if not review or review.decision not in ('accept', 'modify') or review.applied != ctx.config.get('confirmed_intake'):
        return False
    binding = fingerprint(records[0], ctx.config)
    return bool(binding and any(a.kind == 'raw' and a.step == 'preprocess' and a.meta.get('binding') == binding
                                for a in store.load_manifest(base).artifacts))


def reuse_raw(ctx, binding):
    opts = ctx.plan.parsed
    if not opts.get("reuse_preprocess"):
        return None
    if binding:
        base = opts["forked_from"]
        manifest = ctx.store.load_manifest(base)
        fit = next(
            (
                a
                for a in manifest.artifacts
                if a.artifact_id == ctx.store.active_id(base, "ica_fit")
            ),
            None,
        )
        for a in manifest.artifacts:
            if not (
                fit
                and a.artifact_id in fit.parents
                and a.kind == "raw"
                and a.step == "preprocess"
                and a.meta.get("binding") == binding
                and not a.meta.get("superseded")
            ):
                continue
            work = (ctx.store.job_dir(base) / "work").resolve()
            p = (work / a.path).resolve()
            if not p.is_relative_to(work):
                continue
            if not p.is_file() or sha256_file(p) != a.sha256:
                continue
            import mne

            with mne.io.read_raw_fif(p, verbose=False) as raw:
                if len(raw.filenames) != 1:
                    continue
            meta = dict(a.meta)
            analysis_id = meta.get("analysis_pre_ica_artifact")
            if ctx.config.get("wideband_ica_anchor"):
                narrow = manifest.get(analysis_id) if analysis_id else None
                if not narrow or narrow.kind != "raw_analysis_pre_ica" or narrow.meta.get("binding") != binding:
                    continue
                source = (work / narrow.path).resolve()
                if not source.is_relative_to(work) or not source.is_file() or sha256_file(source) != narrow.sha256:
                    continue
                with mne.io.read_raw_fif(source, verbose=False) as analysis:
                    if len(analysis.filenames) != 1:
                        continue
                target = f"versions/{new_id('RAW')}-analysis-raw.fif"
                shutil.copyfile(source, ctx.path(target))
                if sha256_file(ctx.path(target)) != narrow.sha256:
                    raise ValueError(tr("缓存复制校验失败"))
                copy = ctx.add_artifact(narrow.kind, target, "preprocess", meta=dict(narrow.meta, reused_from_job=base,
                                        reused_from_artifact=narrow.artifact_id))
                meta["analysis_pre_ica_artifact"] = copy.artifact_id
            rel = f"versions/{new_id('RAW')}-raw.fif"
            out = ctx.path(rel)
            shutil.copyfile(p, out)
            if sha256_file(out) != a.sha256:
                raise ValueError(tr("缓存复制校验失败"))
            art = ctx.add_artifact(
                "raw",
                rel,
                "preprocess",
                meta={
                    **meta,
                    "reused_from_job": base,
                    "reused_from_artifact": a.artifact_id,
                },
            )
            ctx.store.activate(ctx.job_id, "raw", art)
            ctx.state.update(
                raw=mne.io.read_raw_fif(out, preload=True, verbose=False),
                raw_artifact=art.artifact_id,
            )
            return {"artifact": art.artifact_id, "reused_from": a.artifact_id}
    ctx.warn("上游文件或配置缺少可核验的匹配记录，从原始数据重跑预处理。")

def reuse_clean_raw(ctx):
    """Credit only the standard guided prefix against frozen evidence and real decisions."""
    base = ctx.plan.parsed["forked_from"]
    store = ctx.store
    immediate=base
    active=store.load_manifest(base).get(store.active_id(base,"raw"))
    if active and active.step=="reuse_clean_raw":
        previous_path=store.active_path(base,"raw")
        if sha256_file(previous_path)!=active.sha256 or active.sha256!=active.meta.get("source_sha256"):
            raise ValueError(tr("上版净数据指纹不一致"))
        base=active.meta["base_job_id"]
        if store.active_id(base,"raw")!=active.meta["source_artifact"]:
            return None
    cfg = store.load_config(base)
    expected = ["discover_records","inspect_input","preprocess","ica_review","apply_ica"]
    prefix = ctx.plan.steps[:5]
    if [s.name for s in prefix] != expected or not cfg.get("confirmed_intake"):
        return None
    previous = store.load_job(base)
    if not {s.id for s in prefix} <= set(previous["completed_steps"]):
        return None
    im = store.load_input_manifest(base)
    records = (im or {}).get("records",[])
    if len(records)!=1 or Path(ctx.plan.input_root).resolve()!=Path(records[0]["path"]).resolve():
        return None
    rv = store.load_review(base,"review_ica")
    intake = store.load_review(base,"review_intake")
    base_plan = store.load_plan(base)
    intake_gated = any(s.name == "inspect_input" and s.gate == "review_intake" for s in base_plan.steps)
    human_actors = ("user", "human", "cli-user")
    if not (rv and rv.decision in ("accept", "modify") and rv.decided_by in human_actors):
        return None
    if intake is not None:
        if intake.decision not in ("accept", "modify") or intake.decided_by not in human_actors:
            return None
    elif intake_gated or not cfg.get("auto_confirm_intake_from_user"):
        return None
    manifest = store.load_manifest(base)
    clean = manifest.get(store.active_id(base,"raw"))
    fit = manifest.get(rv.evidence.get("fit_artifact"))
    if not clean or clean.step!="apply_ica" or not fit or fit.artifact_id not in clean.parents or fit.artifact_id!=store.active_id(base,"ica_fit"):
        return None
    pre = next((a for a in manifest.artifacts if a.step=="preprocess" and a.artifact_id in fit.parents),None)
    # The frozen preprocessing fingerprint predates statistics-only revisions.
    # Compare against the original protocol, retaining every signal-processing field.
    binding_cfg = ctx.config
    if cfg.get("study_report") and ctx.config.get("study_report"):
        binding_cfg = {**ctx.config, "study_report": cfg["study_report"]}
    bind = fingerprint(records[0], binding_cfg)
    if not pre or not bind or pre.meta.get("binding")!=bind or cfg.get("ica")!=ctx.config.get("ica"):
        return None
    narrow_id = pre.meta.get("analysis_pre_ica_artifact")
    analysis = manifest.get(narrow_id) if narrow_id else pre
    if not analysis or analysis.artifact_id not in clean.parents or analysis.meta.get("binding") != bind:
        return None
    if ctx.config.get("wideband_ica_anchor") and analysis.kind != "raw_analysis_pre_ica":
        return None
    if intake is not None and intake.applied != cfg.get("confirmed_intake"):
        return None
    if cfg.get("confirmed_intake") != ctx.config.get("confirmed_intake"):
        return None
    if clean.meta.get("ica_config_hash")!=object_hash(cfg.get("ica") or {}) or clean.meta.get("review_sha256")!=object_hash(rv.to_dict()):
        return None
    if clean.meta.get("removed_components") != rv.applied.get("remove",rv.proposal.get("remove")):
        return None
    candidates = [a for a in manifest.artifacts if a.path == "input_evidence.json" and a.step == "inspect_input"]
    digest = cfg.get("input_evidence_sha256")
    if digest != ctx.config.get("input_evidence_sha256"):
        return None
    if digest:
        evidence = next((a for a in candidates if a.sha256 == digest), None)
    elif intake is None and not intake_gated and len(candidates) == 1:
        # Older declaration-confirmed jobs froze the hash only in their artifact manifest.
        evidence = candidates[0]
    else:
        return None
    if not evidence or not evidence.sha256:
        return None
    work=(store.job_dir(base)/"work").resolve()
    for a in (pre, analysis, fit, clean, evidence):
        path=(work/a.path).resolve()
        if not path.is_relative_to(work) or not path.is_file() or sha256_file(path)!=a.sha256:
            raise ValueError(tr("基准产物校验失败，禁止沿用 ICA 决定"))
    import mne
    with mne.io.read_raw_fif(work/clean.path,verbose=False) as raw:
        if len(raw.filenames)!=1:
            return None
    receipt={"derived_from":immediate,"base_job_id":base,"source_artifact":clean.artifact_id,"source_sha256":clean.sha256,
             "fit_sha256":fit.sha256,"review_ica":rv.to_dict(),"review_intake":intake.to_dict() if intake is not None else None}
    for a, rel in ((evidence,"input_evidence.json"),(clean,f"versions/{new_id('RAW')}-raw.fif")):
        out=ctx.path(rel)
        shutil.copyfile(work/a.path,out)
        if sha256_file(out)!=a.sha256:
            raise ValueError(tr("复用产物复制后校验失败"))
        art=ctx.add_artifact(a.kind,rel,"reuse_clean_raw",meta=receipt)
        if a is clean:
            store.activate(ctx.job_id,"raw",art)
    store.save_input_manifest(ctx.job_id,im)
    ctx.state["removed_components"]=list(clean.meta["removed_components"])
    ctx.event("ica.reused_reviewed_raw",rv.review_id,receipt)
    return [s.id for s in prefix]



def reviewed_epoch_source(store, job):
    """Follow exact L1 copies back to the live, accepted epoch artifact."""
    seen = set()
    expected_review = None
    expected_hash = None
    while job and job not in seen and store.exists(job):
        seen.add(job)
        active = store.active_id(job, "epochs")
        if not active:
            return None
        review = store.load_review(job, "review_epochs")
        if review:
            reviewed = (review.applied or {}).get("artifact_id", active)
            if review.decision not in {"accept", "modify"} or reviewed != active:
                return None
            if expected_review is not None:
                if expected_review != review.review_id:
                    return None
                if sha256_file(store.active_path(job, "epochs")) != expected_hash:
                    raise ValueError("epochs_integrity_failure")
            return job, review.review_id
        artifact = store.load_manifest(job).get(active)
        if not artifact or artifact.step != "reuse_reviewed_epochs":
            return None
        meta = artifact.meta
        parent = meta.get("parent_job_id")
        if (not parent or parent != store.load_plan(job).parsed.get("forked_from")
                or not store.exists(parent) or not meta.get("parent_epochs_id")
                or meta["parent_epochs_id"] != store.active_id(parent, "epochs")
                or not meta.get("epoch_review")
                or (expected_review is not None and expected_review != meta["epoch_review"])):
            return None
        if (not artifact.sha256 or (expected_hash and expected_hash != artifact.sha256)
                or sha256_file(store.active_path(job, "epochs")) != artifact.sha256):
            raise ValueError("epochs_integrity_failure")
        expected_review = meta["epoch_review"]
        expected_hash = artifact.sha256
        job = parent
    return None


def epoch_review_id(store, job):
    source = reviewed_epoch_source(store, job)
    return source[1] if source else None


def reuse_reviewed_epochs(ctx):
    """A downstream aggregation change can use the exact accepted parent Epochs."""
    from ..control.context import project
    from ..core.study import StudyStore

    store = ctx.store
    base = ctx.plan.parsed.get("forked_from") or ""
    if not base or not store.exists(base):
        return []
    idx = next((i for i, st in enumerate(ctx.plan.steps) if st.name in {"build_epochs", "build_resting_epochs"}), None)
    if idx is None:
        return []
    snapshot = project(store, base)[0]
    refs = snapshot["refs"]
    if not refs["epochs_id"]:
        return []
    epoch_rev = refs.get("epoch_review")
    inherited = False
    if not epoch_rev:
        # CLI approvals use the same artifact and overlay binding as desktop reviews.
        review = store.load_review(base, "review_epochs")
        if not review or (review.decided_by == "cli-user" and review.decision == "accept"
                          and review.applied.get("artifact_id") == refs["epochs_id"]
                          and review.applied.get("control_binding") == snapshot["binding"]):
            epoch_rev = epoch_review_id(store, base)
            inherited = bool(epoch_rev)
    if not epoch_rev:
        # Explicit user confirmation on a Golden-derived personal copy verifies the frozen epochs artifact
        base_rev = store.load_review(base, "review_epochs")
        base_parsed = store.load_plan(base).parsed or {}
        if not (
            (ctx.plan.parsed.get("forked_from_golden") or base_parsed.get("forked_from_golden"))
            and base_rev
            and base_rev.decided_by == "erp_core_demo_policy"
        ):
            return []
        epoch_rev = base_rev.review_id
    source = store.active_path(base, "epochs")
    hashes = StudyStore(store)._epoch_files(source)
    if len(hashes or {}) != 1 or object_hash(hashes) != refs["epochs_hash"]:
        return []
    im = store.load_input_manifest(base)
    if im:
        store.save_input_manifest(ctx.job_id, im)
    rel = f"versions/{new_id('EP')}-epo.fif"
    out = ctx.path(rel)
    shutil.copyfile(source, out)
    if (sha256_file(out) != hashes[source.name] or project(store, base)[0]["refs"] != refs
            or (inherited and epoch_review_id(store, base) != epoch_rev)):
        out.unlink(missing_ok=True)
        raise ValueError(tr("已确认分段在复用期间换版"))
    origin = store.load_manifest(base).get(refs["epochs_id"])
    meta = {
        "parent_job_id": base,
        "parent_epochs_id": refs["epochs_id"],
        **{k: origin.meta[k] for k in ('qc_mode', 'threshold_uv', 'n_epochs', 'condition_counts') if origin and k in origin.meta},
        "epoch_review": epoch_rev,
        "epoch_origin_step": origin.step if origin else "build_epochs",
    }
    artifact = ctx.add_artifact("epochs", rel, "reuse_reviewed_epochs", meta=meta)
    store.activate(ctx.job_id, "epochs", artifact)
    ctx.event("epochs.reused_reviewed", epoch_rev, meta)
    return [st.id for st in ctx.plan.steps[: idx + 1]]
