# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""CSV and numeric SPSS-compatible wide workbook, with a variable dictionary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import pandas as pd
from ..i18n import tr
from .dl import publish


def export_tables(studies, study_id, table_id, output_format="xlsx", name_template=""):
    mt = studies.get(study_id, table_id, "MT")
    df = pd.DataFrame(mt["payload"]["rows"])
    if output_format == "csv":
        root = studies.root / study_id / "exports"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as stage:
            folder = Path(stage) / "long_table"
            folder.mkdir()
            df.to_csv(folder / "MT.csv", index=False, encoding="utf-8-sig")
            return publish(root, folder, {"table_id": table_id, "parents": [mt["sha256"]]})
    from .column_dictionary import wide_bundle

    wide, schema = wide_bundle(df, name_template)
    dictionary = pd.DataFrame(schema["columns"])
    if output_format not in {"xlsx", "sav"}:
        raise ValueError(tr("请选择 xlsx 或 sav"))
    if output_format == "sav":
        try:
            import pyreadstat
        except ImportError as exc:
            raise ValueError(tr("原生 SAV 需要 pyreadstat；可选择 XLSX 重新导出")) from exc
    root = studies.root / study_id / "exports"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        df.to_csv(folder / "MT.csv", index=False, encoding="utf-8-sig")
        wide.to_csv(folder / "SPSS.csv", index=False, encoding="utf-8-sig")
        from ..core.objects import sha256_file

        schema["csv_sha256"] = sha256_file(folder / "SPSS.csv")
        schema.update(study_id=study_id, table_id=table_id, table_sha256=mt["sha256"])
        (folder / "SPSS.columns.json").write_text(
            json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf8"
        )
        if output_format == "xlsx":
            with pd.ExcelWriter(folder / "SPSS.xlsx", engine="openpyxl") as writer:
                wide.to_excel(writer, index=False, sheet_name="data")
                dictionary.to_excel(writer, index=False, sheet_name="variables")
                pd.DataFrame(
                    [
                        {"group_code": int(k), "group": v}
                        for k, v in schema["group_labels"].items()
                    ],
                    columns=["group_code", "group"],
                ).to_excel(writer, index=False, sheet_name="groups")
                pd.DataFrame(
                    [
                        {
                            "row_grain": schema["row_grain"],
                            "study_id": study_id,
                            "table_id": table_id,
                        }
                    ]
                ).to_excel(writer, index=False, sheet_name="study")
        else:
            pyreadstat.write_sav(
                wide,
                str(folder / "SPSS.sav"),
                column_labels={c["variable"]: c["label"] for c in schema["columns"]},
                variable_value_labels=(
                    {
                        "group_code": {
                            int(k): v for k, v in schema["group_labels"].items()
                        }
                    }
                    if schema["group_labels"]
                    else None
                ),
            )
        return publish(root, folder, {"table_id": table_id, "parents": [mt["sha256"]]})


def _report_inputs(store, study):
    from ..core.objects import object_hash
    bindings = {}
    for member in study["payload"]["members"]:
        jid = member["job_id"]
        from ..runtime.cohort_gates import review_identity
        cfg = store.load_config(jid) or {}
        bindings[jid] = [review_identity(store,jid), cfg.get("study_report"), cfg.get("erp")]
    return object_hash([study["id"], bindings])


def _verified_report(directory, digest):
    from ..core.objects import object_hash, sha256_file
    manifest = json.loads((directory / "export_manifest.json").read_bytes())
    if manifest.get("sha256") != digest or object_hash({k: v for k, v in manifest.items() if k != "sha256"}) != digest:
        raise ValueError("report_manifest_changed")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or sha256_file(directory / name) != expected:
            raise ValueError("report_files_changed")
    return manifest


def sign_study_report(store, card, actor):
    from docx import Document
    from ..core.study import StudyStore
    from shutil import copyfile
    directory = Path(card["evidence"]["directory"])
    manifest = _verified_report(directory, card["upstream_stamp"]["bundle"])
    studies = StudyStore(store)
    if studies.stale(manifest["study"]) or _report_inputs(store, studies.load(manifest["study"])) != manifest["inputs"]:
        raise ValueError("report_inputs_changed")
    with TemporaryDirectory(dir=directory.parent) as tmp:
        folder = Path(tmp) / "signed"
        folder.mkdir()
        for name in manifest["files"]:
            if name != "report.docx":
                copyfile(directory / name, folder / name)
        doc = Document(directory / "report.docx")
        doc.paragraphs[0].text = "ERP"
        doc.add_paragraph(f"{actor} · {card['card_id']} · SHA-256 {manifest['files']['report.docx']}")
        doc.save(folder / "report.docx")
        return publish(directory.parent, folder, {"study": manifest["study"], "status": "signed",
                       "review_level": "human_verified", "actor": actor, "draft": manifest["sha256"],
                       "window_policy": manifest.get("window_policy", "uniform"),
                       "window_policy_basis": manifest.get("window_policy_basis", ""),
                       "subject_windows": manifest.get("subject_windows", {})})


def report_options(spec):
    from math import isfinite
    if not isinstance(spec, dict):
        raise ValueError("invalid_report_options")
    window = spec.get("topography_window_ms", [250, 400])
    if (not isinstance(window, (list, tuple)) or len(window) != 2
            or any(type(v) not in (float, int) or not isfinite(v) for v in window) or window[0] >= window[1]):
        raise ValueError("invalid_topography_window_ms")
    permutations = spec.get("n_permutations", 1000)
    if type(permutations) is not int or permutations < 1:
        raise ValueError("invalid_permutation_count")
    return window, permutations


def deliver_study_report(store, job_ids, output, *, kind="study_report", plot_options=None, window_policy=None, window_policy_basis=""):
    """Deliver task-specific paired contrasts from the reviewed epoch versions."""
    import json
    import numpy as np
    import mne
    from pathlib import Path
    from scipy.stats import ttest_1samp
    from matplotlib.figure import Figure
    from matplotlib import font_manager
    from matplotlib.text import Text
    from docx import Document
    from docx.shared import Inches
    from ..core.study import StudyStore
    from ..core.objects import object_hash
    from ..measures.erp import select_condition
    from ..pipeline.strategies import evoked_aggregator
    from ..runtime.cohort_gates import VALID_WINDOW_POLICIES, active_window_policy
    from ..stats import cluster_perm

    if kind not in {"study_report", "erp_figures", "stats_table", "word_report"}:
        raise ValueError("unsupported_delivery_kind")
    options = plot_options or {}
    if window_policy is None:
        policy, basis = active_window_policy(store, job_ids)
        if window_policy_basis:
            basis = str(window_policy_basis).strip()
    else:
        policy = str(window_policy).strip().lower()
        basis = str(window_policy_basis or "").strip()
    if policy not in VALID_WINDOW_POLICIES:
        raise ValueError("invalid_window_policy")
    want_word = kind in {"study_report", "word_report"}
    want_figures = kind != "stats_table"
    studies = StudyStore(store)
    members = []
    for jid in job_ids:
        cfg = store.load_config(jid) or {}
        from ..runtime.cohort_gates import review_identity
        review_identity(store, jid)
        members.append({"job_id":jid, "identity":cfg.get("identity"), "task":cfg.get("task")})
    study = studies.create(members)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    inputs = _report_inputs(store, study)
    from ..application.cohort_state import DELIVERY_SCHEMA_VERSIONS
    schema = DELIVERY_SCHEMA_VERSIONS.get(kind, 2 if kind == "study_report" else 1)
    for item in output.glob("*/export_manifest.json"):
        previous = json.loads(item.read_bytes())
        if (previous.get("status") == "draft" and previous.get("inputs") == inputs
                and previous.get("kind", "study_report") == kind and previous.get("plot_options", {}) == options
                and previous.get("window_policy", "uniform") == policy
                and previous.get("window_policy_basis", "") == basis
                and previous.get("schema_version", 1) == schema):
            return {"directory": str(item.parent), "manifest": _verified_report(item.parent, item.parent.name)}
    with TemporaryDirectory(dir=output) as stage:
        folder = Path(stage)/"bundle"
        folder.mkdir()
        document = Document() if want_word else None
        if want_word:
            document.add_heading("ERP · DRAFT", 0)
        metrics, contrasts, waves, all_clusters, subject_windows = [], [], {}, {}, {}
        seen = set()
        installed = {font.name for font in font_manager.fontManager.ttflist}
        cjk = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC",
                                      "WenQuanYi Micro Hei") if name in installed), None)

        def save_figure(fig, stem, metadata=None):
            if cjk:
                for text in fig.findobj(Text):
                    text.set_family(["DejaVu Sans", cjk])
            png = folder / (stem + ".png")
            fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight")
            fig.savefig(folder / (stem + ".svg"), facecolor="white", bbox_inches="tight", metadata=metadata)
            if want_word:
                document.add_picture(str(png), width=Inches(5.7))
            fig.clear()
        for index, member in enumerate(study["payload"]["members"], 1):
            jid, sid, task = member["job_id"], member["subject_id"], member.get("task")
            if not task or (sid,task) in seen:
                raise ValueError("ambiguous_subject_task")
            seen.add((sid,task))
            cfg = store.load_config(jid)
            spec = cfg["study_report"]
            pair = spec["conditions"]
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("two_distinct_conditions_required")
            ep = studies.read_epochs(member)
            ep.pick("eeg", exclude="bads")
            (start_ms, end_ms), permutations = report_options(spec)
            stat_chans = spec.get("channels") or ["Cz", "Pz"]
            display_chans = ([options["channel"]] if options.get("channel")
                             else options.get("channels") or stat_chans)
            stat_indices = [ep.ch_names.index(ch) for ch in stat_chans]
            display_indices = [ep.ch_names.index(ch) for ch in display_chans]
            subs = [select_condition(ep,c) for c in pair]
            if set(subs[0].selection) & set(subs[1].selection):
                raise ValueError("overlapping_condition_trials")
            agg = cfg.get("erp") or {}
            method = agg.get("aggregator", "kde")
            aggregator = evoked_aggregator(method, **agg)
            ev = [aggregator.aggregate(sub).data * 1e6 for sub in subs]
            diff = ev[0] - ev[1]
            stem = f"record-{index:03}"
            if want_word:
                document.add_heading(f"{sid} · {task} · {pair[0]} − {pair[1]}", 1)
            if want_figures:
                for panel_kind in ("conditions", "difference"):
                    fig = Figure(figsize=(7,3))
                    panels = fig.subplots(1,len(display_chans), squeeze=False)[0]
                    for ch,ci,ax in zip(display_chans,display_indices,panels):
                        if panel_kind == "conditions":
                            for c,data in zip(pair,ev):
                                ax.plot(ep.times*1000,data[ci], label=c)
                            ax.legend()
                        else:
                            ax.plot(ep.times*1000,diff[ci])
                        ax.set(title=ch, xlabel="ms", ylabel="µV")
                        ax.axhline(0,color="grey",lw=.6)
                        ax.set_xlim(left=options.get("tmin_ms"), right=options.get("tmax_ms"))
                    display = {"channels": display_chans, "channel": display_chans[0] if len(display_chans) == 1 else None,
                               "tmin_ms": ax.get_xlim()[0], "tmax_ms": ax.get_xlim()[1]}
                    save_figure(fig, f"{stem}-{panel_kind}", {"Description": json.dumps(display)})
                if start_ms < ep.times[0] * 1000 or end_ms > ep.times[-1] * 1000:
                    raise ValueError("topography_window_outside_epochs")
                top = (ep.times >= start_ms / 1000) & (ep.times <= end_ms / 1000)
                coords = np.asarray([c["loc"][:3] for c in ep.info["chs"]])
                if not top.any() or not np.isfinite(coords).all() or len(np.unique(coords,axis=0))<3:
                    raise ValueError("topography_requires_coordinates_and_window")
                fig = Figure(figsize=(3.4,3))
                ax = fig.subplots()
                im,_ = mne.viz.plot_topomap(diff[:,top].mean(-1), ep.info, axes=ax, show=False)
                ax.set_title(f"{start_ms:g}–{end_ms:g} ms")
                fig.colorbar(im,ax=ax,label="µV")
                save_figure(fig,f"{stem}-topography")
            if want_word:
                windows = ", ".join(f"{name} {lo * 1000:g}–{hi * 1000:g} ms"
                                    for name, (lo, hi) in spec["windows"].items())
                document.add_paragraph(f"{', '.join(stat_chans)} · {windows} · {method} · {permutations} permutations")
            for window,(lo,hi) in spec["windows"].items():
                if not ep.times[0] <= lo < hi <= ep.times[-1]:
                    raise ValueError("metric_window_outside_epochs")
                lo_ms = round(float(lo) * 1000.0, 6)
                hi_ms = round(float(hi) * 1000.0, 6)
                subject_windows.setdefault(task, {}).setdefault(window, {})[sid] = [lo_ms, hi_ms]
                mask = (ep.times>=lo) & (ep.times<=hi)
                for ci,ch in zip(stat_indices,stat_chans):
                    for c,sub,data in zip(pair,subs,ev):
                        metrics.append(dict(subject_id=sid,task=task,condition=c,channel=ch,window=window,
                                            mean_uv=float(data[ci,mask].mean()),n_trials=len(sub),aggregator=method,
                                            window_start_ms=lo_ms,window_end_ms=hi_ms))
                    contrasts.append(dict(subject_id=sid,task=task,contrast=f"{pair[0]} − {pair[1]}",channel=ch,window=window,
                                          window_start_ms=lo_ms,window_end_ms=hi_ms,value=diff[ci,mask].mean()))
            if want_figures:
                for ci,ch in zip(stat_indices,stat_chans):
                    waves.setdefault((task,tuple(pair),ch),[]).append((sid,ep.times,diff[ci],permutations,
                        [sub.get_data(picks=[ch])[:,0]*1e6 for sub in subs]))
        summary = []
        for keys, group in pd.DataFrame(contrasts).groupby(["task","contrast","channel","window"]):
            bounds_pairs = sorted({(float(r.window_start_ms), float(r.window_end_ms)) for r in group.itertuples()})
            if len(bounds_pairs) > 1:
                detail = "; ".join(f"{r.subject_id}:{float(r.window_start_ms):g}–{float(r.window_end_ms):g} ms"
                                   for r in group.sort_values("subject_id").itertuples())
                if policy != "individualized":
                    raise ValueError(f"heterogeneous_metric_windows: {keys[0]} / {keys[3]} ({detail})")
                w_start, w_end, w_bounds = np.nan, np.nan, detail
            else:
                w_start, w_end = bounds_pairs[0]
                w_bounds = f"{w_start:g}–{w_end:g} ms"
            values = group.value.to_numpy()
            n = len(values)
            sd = values.std(ddof=1) if n>1 else np.nan
            t,p = ttest_1samp(values,0) if n>1 and sd>0 else (np.nan,np.nan)
            summary.append(dict(
                zip(("task","contrast","channel","window"),keys),
                mean=values.mean(),SD=sd,n_subjects=n,t=t,p=p,dz=values.mean()/sd if sd>0 else np.nan,
                window_policy=policy,window_policy_basis=basis,
                window_start_ms=w_start,window_end_ms=w_end,window_bounds_ms=w_bounds,
            ))
        for index,((task,pair,ch),items) in enumerate(waves.items(),1):
            ids, times, data, counts, trials = zip(*items)
            if len(set(counts)) != 1:
                raise ValueError("inconsistent_permutation_count")
            permutations = counts[0]
            if not all(np.array_equal(times[0],t) for t in times):
                raise ValueError("incompatible_time_grids")
            if len(ids)>=3:
                output_maps=[("group",np.mean(data,axis=0),cluster_perm.fit((np.stack(data),None,{"time_ms":(times[0]*1000).tolist()},list(ids)),
                    {"threshold":2.0,"permutations":permutations,"seed":0}))]
            else:
                output_maps=[(sid,curve,cluster_perm.single_subject_trials(*ab, permutations=permutations)) for sid,curve,ab in zip(ids,data,trials)]
            for num,(owner,curve,result) in enumerate(output_maps,1):
                fig=Figure(figsize=(6,2.6));ax=fig.subplots()
                ax.plot(times[0]*1000,curve)
                ax.set_xlim(left=options.get("tmin_ms"), right=options.get("tmax_ms"))
                title = f"{task} · {ch} · {owner}"
                if result.get("exploratory"):
                    title += " · 单被试、探索性 / single-subject exploratory" if cjk else " · single-subject exploratory"
                ax.set(title=title,xlabel="ms",ylabel="µV")
                for cluster in result["clusters"]:
                    if cluster["p_cluster"] < .05:
                        points=np.asarray(cluster["indices"]).ravel()
                        ax.axvspan(times[0][points.min()]*1000,times[0][points.max()]*1000,alpha=.18)
                stem=f"cluster-{index}-{num}"
                all_clusters[stem]={"task":task,"channel":ch,"conditions":pair,"owner":owner,**result}
                save_figure(fig,stem)
        if kind in {"study_report", "stats_table"}:
            pd.DataFrame(metrics).to_csv(folder/"long.csv",index=False)
            pd.DataFrame(summary).to_csv(folder/"group.csv",index=False)
        (folder/"clusters.json").write_text(json.dumps(all_clusters, ensure_ascii=False, allow_nan=False),encoding="utf8")
        if want_word:
            document.add_heading("Paired contrasts (µV)",1)
            if policy == "individualized":
                document.add_paragraph(f"Window policy: individualized ({basis or 'authorized per subject'})")
            table=document.add_table(rows=0,cols=7)
            for cell,text in zip(table.add_row().cells,("Task / contrast","Sensor / window","Mean ± SD","N","t","p","dz")):
                cell.text=text
            for r in summary:
                win_label = f"{r['channel']} / {r['window']} ({r['window_bounds_ms']})"
                for cell,value in zip(table.add_row().cells,(r['task']+' / '+r['contrast'],win_label,f"{r['mean']:.3g} ± {r['SD']:.3g}",r['n_subjects'],r['t'],r['p'],r['dz'])):
                    cell.text=str(value)
            document.save(folder/"report.docx")
        return publish(output,folder,{"study":study["id"],"status":"draft","inputs":inputs,"kind":kind,"schema_version":schema,"plot_options":options,"window_policy":policy,"window_policy_basis":basis,"subject_windows":subject_windows,"n_subjects":len({s for s,_ in seen})})
