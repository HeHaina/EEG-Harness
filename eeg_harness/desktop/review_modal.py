# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Version-bound local review, with one background evidence load per selection."""

from pathlib import Path
import json
import numpy as np
from PySide6.QtCore import Qt, QObject, QRunnable, QThreadPool, QTimer, Signal, QSize
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QMessageBox,
    QSplitter,
    QWidget,
)
from ..core.objects import Event, now_iso, object_hash, sha256_file
from ..pipeline.review_preview import (
    WindowedIcaSession,
    compute_eog_scores,
    prepare_ica,
    source_evidence,
    trial_choices,
    trial_payload,
)
from ..i18n import N_, tr
from .i18n_qt import install as install_i18n
from .appearance import connect_appearance


class StaleError(ValueError):
    """Frozen evidence no longer matches the current object version.

    Carried as a type instead of a message substring so localisation never
    changes control flow.
    """


STALE_PREFIX = "stale_input"


def binding(store, jid, gate):
    rv = store.load_review(jid, gate)
    if not rv or rv.decision != "pending":
        raise StaleError(tr("复核已换版或已经签发"))
    job = store.load_job(jid)
    if job["state"] != "awaiting_review":
        raise ValueError(tr("当前任务未停在待签版本"))
    manifest = store.load_manifest(jid)
    ids = []
    if gate == "review_ica":
        raw = store.active_id(jid, "raw")
        fit = store.active_id(jid, "ica_fit")
        if fit != rv.evidence.get("fit_artifact"):
            raise StaleError(tr("ICA 拟合已换版"))
        if fit and (not raw or raw not in manifest.get(fit).parents):
            raise ValueError(tr("ICA 拟合不属于当前 Raw"))
        ids = [raw, fit]
        ids += [
            a.artifact_id
            for a in manifest.artifacts
            if a.step == "ica" and a.kind == "figure" and not a.meta.get("superseded")
        ]
    else:
        p = rv.proposal
        if p["epochs_id"] != store.active_id(jid, "epochs"):
            raise StaleError(tr("分段已换版"))
        props = [
            a
            for a in manifest.artifacts
            if a.kind == "review"
            and a.step == "detect_epoch_artifacts"
            and not a.meta.get("superseded")
        ]
        if not props or props[-1].artifact_id != p["proposal_id"]:
            raise StaleError(tr("建议已换版"))
        ids = [p["epochs_id"], p["proposal_id"], *props[-1].parents]
    files = {}
    for aid in dict.fromkeys(i for i in ids if i):
        a = manifest.get(aid)
        path = store.job_dir(jid) / "work" / a.path
        st = path.stat()
        files[aid] = (str(path), a.sha256, st.st_size, st.st_mtime_ns)
    return (
        (jid, rv.review_id, object_hash([rv.to_dict(), files, store.load_config(jid)])),
        files,
        rv,
    )


def load_data(store, jid, gate, segment):
    import mne

    token, files, rv = binding(store, jid, gate)
    for path, sha, *_ in files.values():
        if sha256_file(path) != sha:
            raise StaleError(tr("证据文件 SHA-256 校验失败"))
    p = rv.proposal
    if gate == "review_autoreject":
        evidence = json.loads(Path(files[p["proposal_id"]][0]).read_bytes())
        if (
            evidence["epochs_id"] != p["epochs_id"]
            or evidence["bad_trials"] != p["bad_trials"]
            or evidence["reasons"]["interpolate"] != p["interpolate"]
        ):
            raise StaleError(tr("建议载荷与冻结证据不一致"))
        ep = mne.read_epochs(files[p["epochs_id"]][0], preload=False, verbose=False)
        return token, rv, dict(epochs=ep)
    raw_id = store.active_id(jid, "raw")
    fit_id = rv.evidence.get("fit_artifact")
    figures = [v[0] for v in files.values() if Path(v[0]).suffix.lower() == ".png"]
    if not raw_id or not fit_id:
        return (
            token,
            rv,
            dict(note=tr("仅静态证据：没有冻结的 Raw 与拟合配对。"), figures=figures),
        )
    fit = mne.preprocessing.read_ica(files[fit_id][0], verbose=False)
    cfg = store.load_config(jid) or {}
    with mne.io.read_raw_fif(files[raw_id][0], preload=False, verbose=False) as raw:
        sf = raw.info["sfreq"]
        eeg = [
            raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude="bads")
        ]
        names = [
            ch
            for name in ("FP1", "FP2", "PZ", "C3", "C4", "CZ")
            for ch in eeg
            if ch.upper() == name
        ] or eeg[:3]
        if not names:
            return (
                token,
                rv,
                dict(note=tr("仅静态证据：缺少有效 EEG 导联。"), figures=figures),
            )
        # Start with continuous data; the condition overlay is a separate optional check.
        n = min(raw.n_times, max(1, int(12 * sf)))
        start = min(max(0, segment) * n, raw.n_times - n)
        section = raw.copy().crop(start / sf, (start + n - 1) / sf).load_data()
        x = section.times + start / sf
        note = tr(
            "连续片段 · 起点 {t} s · 未按实验条件分组", t=f"{start / sf:.1f}"
        )
        try:
            from ..pipeline.steps import MASTOID_REFERENCES, reference_pair
            from ..pipeline.review_preview import make_locked_ica_loader
            post = cfg.get("reference_stage") == "post_ica"
            mastoids = reference_pair(section, cfg) if post and cfg.get("reference") in MASTOID_REFERENCES else []
            post_avg = post and cfg.get("reference") == "average"
            cache = prepare_ica(
                section,
                fit,
                names,
                post_average=post_avg,
                post_mastoids=mastoids,
            )
            win_session = WindowedIcaSession(raw, fit, post_average=post_avg, post_mastoids=mastoids)
            eog_scores = compute_eog_scores(raw, fit)
        except ValueError as e:
            return token, rv, dict(note=str(e), figures=figures)
        return (
            token,
            rv,
            dict(
                cache=cache,
                window_session=win_session,
                raw_path=Path(files[raw_id][0]),
                eog_scores=eog_scores,
                fit_artifact_id=fit_id,
                review_version=rv.review_id,
                locked_loader=make_locked_ica_loader(files[raw_id][0], fit, names, cfg,
                    store.job_dir(jid) / "work" / "input_evidence.json",
                    post_average=post_avg, post_mastoids=mastoids),
                source=source_evidence(
                    raw, fit, start),
                highpass=float(raw.info["highpass"]),
                lowpass=float(raw.info["lowpass"]), notch=cfg.get("notch") or [],
                x=x,
                note=note,
                figures=figures,
                fit=fit,
                conditions=[],
                sf=sf,
                continuous=True,
                segments=min(20, max(1, int(np.ceil(raw.n_times / (12 * sf))))),
            ),
        )


class Signals(QObject):
    ready = Signal(int, object, object)


class Loader(QRunnable):
    def __init__(self, seq, fn):
        super().__init__()
        self.seq = seq
        self.fn = fn
        self.signals = Signals()

    def run(self):
        try:
            r = self.fn()
            self.signals.ready.emit(self.seq, r, None)
        except Exception as e:
            self.signals.ready.emit(self.seq, None, str(e))


class ReviewFlowController(QDialog):
    def __init__(self, w, ids):
        super().__init__(w)
        self.w = w
        self.ids = ids
        self.idx = 0
        self.seq = 0
        self.bound = None
        self.resize(1000, 680)
        self.setWindowTitle(tr("人工复核"))
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 16, 20, 16)
        v.setSpacing(10)
        self.kicker = QLabel(objectName="journalKicker")
        v.addWidget(self.kicker)
        head = QHBoxLayout()
        v.addLayout(head)
        self.title = QLabel(objectName="journalHeadline")
        head.addWidget(self.title, 1)
        self.skip = QPushButton(tr("跳过此条 →"))
        self.skip.setObjectName("journalLink")
        head.addWidget(self.skip)
        self.skip.clicked.connect(self.next)
        self.section = QComboBox()
        self.section.activated.connect(self.load)
        v.addWidget(self.section)
        split = QSplitter()
        v.addWidget(split, 1)
        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setIconSize(QSize(62, 56))
        self.tree.setColumnWidth(0, 165)
        self.tree.setHeaderLabels([tr("复核对象"), tr("建议与处理")])
        from .review_controls import ComponentGrid, ReviewKeys
        left=QWidget()
        lv=QVBoxLayout(left)
        self.grid=ComponentGrid(self)
        lv.addWidget(self.grid)
        lv.addWidget(self.tree)
        split.addWidget(left)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        right = QWidget()
        rv = QVBoxLayout(right)
        self.monitor = QComboBox()
        self.monitor.activated.connect(self.draw)
        rv.addWidget(self.monitor)
        from PySide6.QtWidgets import QCheckBox
        self.blind = QCheckBox(tr("隐藏建议标签（独立复核）"))
        self.blind.setChecked(False)
        self.blind.toggled.connect(self.refresh_labels)
        lv.insertWidget(0, self.blind)
        self.extended = QCheckBox(tr("展开工频范围"))
        self.extended.toggled.connect(self.draw)
        rv.addWidget(self.extended)
        self.source_fig = Figure(layout="constrained",figsize=(6,2))
        self.source_canvas = FigureCanvasQTAgg(self.source_fig)
        rv.addWidget(self.source_canvas,1)
        self.map_label = QLabel()
        self.map_label.hide()
        self.fig = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        rv.addWidget(self.canvas, 1)
        from .ica_controller import IcaReviewController
        from .ica_triad import IcaTriadWidget
        self.triad = IcaTriadWidget(w.appearance)
        self.triad.mode.setCurrentIndex(self.triad.mode.findData("focus"))
        self.triad.hide()
        self._ctrl_sync = False
        self.triad.changed.connect(self._set_triad_choice)
        self.triad.focused.connect(self._focus_triad_item)
        self.triad.blindToggled.connect(lambda b: self.blind.setChecked(b) if self.blind.isChecked() != b else None)
        rv.addWidget(self.triad, 2)
        split.addWidget(right)
        split.setSizes([325, 595])
        connect_appearance(self, w.appearance, self.draw)
        self.tree.itemChanged.connect(self._on_tree_change)
        self.tree.currentItemChanged.connect(lambda *_: self.draw())
        self.info = QLabel(objectName="journalMeta")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.note = QLineEdit()
        self.note.setPlaceholderText(tr("审签备注（可选）"))
        v.addWidget(self.note)
        row = QHBoxLayout()
        row.setSpacing(8)
        v.addLayout(row)
        self.reject_btn = QPushButton(tr("驳回并暂停"))
        self.reject_btn.setObjectName("dangerGhost")
        self.reject_btn.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.reject_btn)
        self.reject_btn.clicked.connect(lambda: self.sign(True))
        keep = QPushButton(tr("全部保留"))
        keep.setObjectName("soft")
        keep.setCursor(Qt.PointingHandCursor)
        row.addWidget(keep)
        self.keep_btn = keep
        keep.clicked.connect(self.keep)
        suggested = QPushButton(tr("采用本版建议"))
        self.suggested = suggested
        suggested.setObjectName("soft")
        suggested.setCursor(Qt.PointingHandCursor)
        row.addWidget(suggested)
        suggested.clicked.connect(self.suggest)
        self.inspect = QPushButton(tr("工作台精看"))
        self.inspect.setObjectName("journalLink")
        self.inspect.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.inspect)
        self.inspect.clicked.connect(self.inspect_current)
        row.addStretch(1)
        self.sign_btn = QPushButton(tr("签发并继续"))
        self.sign_btn.setObjectName("primary")
        self.sign_btn.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.sign_btn)
        self.sign_btn.clicked.connect(lambda: self.sign(False))
        self.keys=ReviewKeys(self)
        self.load(0)

    def _set_triad_choice(self, component, enabled):
        if self._ctrl_sync:
            return
        for index, item, _, _ in self.items:
            if component == index:
                item.setCheckState(0, Qt.Checked if enabled else Qt.Unchecked)
                break

    def _on_tree_change(self, item, column):
        if self.bound and self.gate == "review_ica" and column == 0:
            index = self.tree.indexOfTopLevelItem(item)
            if index >= 0:
                self._bound_ctrl.set_excluded(self.items[index][0], item.checkState(0) == Qt.Checked)
            return
        self.draw()

    def _sync_tree_from_ctrl(self, selected: list[int]):
        if self._ctrl_sync or self.gate != "review_ica":
            return
        self._ctrl_sync = True
        try:
            chosen = set(selected)
            self.tree.blockSignals(True)
            for index, item, _, _ in self.items:
                item.setCheckState(0, Qt.Checked if index in chosen else Qt.Unchecked)
            self.tree.blockSignals(False)
        finally:
            self._ctrl_sync = False
        self.draw()

    def _focus_triad_item(self, component):
        for index, item, _, _ in self.items:
            if component == index:
                self.tree.setCurrentItem(item)
                break

    def inspect_current(self):
        if not self.bound:
            return
        jid = self.ids[self.idx]
        if binding(self.w.store, jid, self.gate)[0] != self.bound:
            return
        slot = "raw" if self.gate == "review_ica" else "epochs"
        path = self.w.store.active_path(jid, slot)
        if (
            path
            and self.w._activate_chat_owner(jid)
            and self.w.open_path_viewer(str(path), embed=True)
        ):
            self.reject()

    def keep(self):
        for _, item, combo, _ in self.items:
            if combo:
                index = combo.findData("keep")
                if index >= 0:
                    combo.setCurrentIndex(index)
            else:
                item.setCheckState(0, Qt.Unchecked)

    def suggest(self):
        if self.bound:
            if self.gate == "review_ica":
                if self.blind.isChecked():
                    return
                self._bound_ctrl.replace_excluded(self.rv.proposal.get("suggested_remove", self.rv.proposal["remove"]))
                return
            self.populate()

    def load(self, segment):
        if getattr(self, "_bound_ctrl", None) is not None:
            self._bound_ctrl.selectionChanged.disconnect(self._sync_tree_from_ctrl)
            self._bound_ctrl = None
        self.seq += 1
        self.bound = None
        if self.keys.held.intersection((Qt.Key_Return,Qt.Key_Enter,Qt.Key_Control)):
            self.keys.blocked=True
        self.keys.before=False
        self.grid.hide()
        self.source_canvas.hide()
        self.extended.hide()
        self.data = {}
        self.items = []
        self.sign_btn.setText(
            tr("签发并进入下一位")
            if self.idx + 1 < len(self.ids)
            else tr("签发并继续")
        )
        self.sign_btn.setEnabled(False)
        self.reject_btn.setEnabled(False)
        self.inspect.setEnabled(False)
        self.tree.clear()
        self.map_label.clear()
        self._maps = {}
        self.fig.clear()
        self.canvas.draw()
        self.info.setText(tr("正在校验证据并准备预览…"))
        jid = self.ids[self.idx]
        s = self.w.store.snapshot(jid)
        rv = next(
            (
                r
                for r in s["reviews"]
                if r["decision"] == "pending"
                and r["gate"] in {"review_ica", "review_autoreject"}
            ),
            None,
        )
        self.title.setText(
            tr(
                "第 {n}/{total} 条 · {name} · {jid}",
                n=self.idx + 1,
                total=len(self.ids),
                name=Path(s["plan"].get("input_root") or "").name,
                jid=jid,
            )
        )
        if not rv:
            self.info.setText(tr("此条已不在待审状态，可以跳过。"))
            return
        gate = self.gate = rv["gate"]
        self.keep_btn.setText(
            tr("全部保留 (remove=[])") if gate == "review_ica" else tr("全部保留")
        )
        self.blind.setVisible(gate == "review_ica")
        self.suggested.setEnabled(gate != "review_ica" or not self.blind.isChecked())
        self.kicker.setText(
            tr(
                "连续复核  /  {section}",
                section=tr("ICA 成分") if gate == "review_ica" else tr("坏试次建议"),
            )
        )
        store = self.w.store
        worker = Loader(self.seq, lambda: load_data(store, jid, gate, segment))
        worker.signals.ready.connect(self.loaded)
        QThreadPool.globalInstance().start(worker)

    def loaded(self, seq, result, error):
        if seq != self.seq:
            return
        if error:
            self.info.setText(tr("无法签发：{detail}", detail=error))
            return
        token, self.rv, self.data = result
        try:
            if binding(self.w.store, self.ids[self.idx], self.gate)[0] != token:
                raise StaleError(tr("证据已换版"))
        except Exception as e:
            self.info.setText(tr("无法签发：{detail}", detail=str(e)))
            return
        self.bound = token
        self.inspect.setEnabled(True)
        self.monitor.blockSignals(True)
        self.monitor.clear()
        if "cache" in self.data:
            names = self.data["cache"].names
            from ..intake.profiler import normalize_channel_name
            preferred = [name for target in ("Fp1", "Pz") for name in names
                         if normalize_channel_name(name) == target][:2]
            pair = list(dict.fromkeys([*preferred, *names]))[:2]
            self.monitor.addItem(tr("双导对照 · {names}", names=" / ".join(pair)), pair)
            for name in names:
                self.monitor.addItem(name, [name])
        self.monitor.setVisible(bool(self.monitor.count()))
        self.monitor.blockSignals(False)
        self.tree.setHeaderLabels(
            [tr("成分 · 勾选拟剔除"), tr("本版建议")]
            if self.gate == "review_ica"
            else [tr("试次 / 通道"), tr("处理")]
        )
        i = max(0, self.section.currentIndex())
        self.section.clear()
        self.section.addItems(
            self.data.get("conditions", [])
            + [
                tr("连续片段 {n}", n=j + 1)
                for j in range(self.data.get("segments", 0))
            ]
        )
        self.section.setCurrentIndex(i)
        self.section.setVisible(self.section.count() > 1)
        if self.gate == "review_ica":
            from .ica_controller import IcaReviewController
            ctrl = IcaReviewController.for_version(
                job_id=self.ids[self.idx],
                fit_artifact_id=self.rv.evidence.get("fit_artifact") or "",
                review_version=self.rv.review_id,
            )
            ctrl.seed_excluded(self.rv.proposal.get("last_removed", []))
            self._bound_ctrl = ctrl
            ctrl.selectionChanged.connect(self._sync_tree_from_ctrl)
            self.triad.set_controller(ctrl)
        self.triad.bind(self.data, self.rv.evidence.get("components", []))
        self.triad.set_display_polarity(self.w.wb_polarity.isChecked())
        self.populate()
        self.canvas.draw()  # Do not unlock against a queued redraw of the previous subject.

        def unlock():
            if self.seq == seq and self.bound == token:
                self.reject_btn.setEnabled(True)
                self.sign_btn.setEnabled(self.valid_selection())

        QTimer.singleShot(300, self, unlock)

    def refresh_labels(self):
        if not self.bound or self.gate != "review_ica":
            return
        self.suggested.setEnabled(not self.blind.isChecked())
        if hasattr(self, "triad"):
            self.triad.controller.set_blind(self.blind.isChecked())
        focus = self.tree.currentItem()
        self.tree.blockSignals(True)
        for _, it, _, _ in self.items:
            it.setText(1, "" if self.blind.isChecked() else it.data(1, Qt.UserRole))
        self.tree.blockSignals(False)
        self.grid.show_page(self.grid.page)
        if focus is not None:
            self.tree.setCurrentItem(focus)
        self.draw()

    def populate(self):
        self.tree.blockSignals(True)
        self.tree.clear()
        self.items = []
        if self.gate == "review_ica":
            for c in self.rv.evidence.get("components", []):
                k = c["component"]
                suggested = (
                    tr("建议剔除")
                    if k in self.rv.proposal.get("suggested_remove", self.rv.proposal["remove"])
                    else tr("建议保留")
                )
                item = QTreeWidgetItem([f"IC {k}", str(c.get("label") or suggested)])
                item.setData(1, Qt.UserRole, item.text(1))
                if self.blind.isChecked():
                    item.setText(1, "")
                self.tree.addTopLevelItem(item)
                item.setCheckState(
                    0,
                    (
                        Qt.Checked
                        if k in self._bound_ctrl.exclude_set
                        else Qt.Unchecked
                    ),
                )
                self.items.append((k, item, None, []))
        else:
            for i, drop, chs in trial_choices(self.rv.proposal):
                item = QTreeWidgetItem([tr("试次 {n}", n=i + 1)])
                self.tree.addTopLevelItem(item)
                combo = QComboBox()
                options = []
                if drop:
                    options.append(("drop", N_("剔除")))
                if chs:
                    options.append(("repair", N_("修补")))
                options.append(("keep", N_("保留")))
                install_i18n().bind_combo(combo, options)  # i18n: dynamic (N_ table)
                self.tree.setItemWidget(item, 1, combo)
                children = []
                for ch in chs:
                    child = QTreeWidgetItem([ch])
                    item.addChild(child)
                    child.setCheckState(0, Qt.Checked)
                    children.append((ch, child))
                self.items.append((i, item, combo, children))
                combo.currentIndexChanged.connect(lambda *_: self.draw())
                item.setExpanded(True)
        if self.items:
            self.tree.setCurrentItem(self.items[0][1])
        self.tree.blockSignals(False)
        self.tree.setVisible(self.gate!="review_ica")
        self.grid.setVisible(self.gate=="review_ica")
        if self.gate=="review_ica":
            self.grid.show_page(0)
        self.draw()

    def valid_selection(self):
        try:
            self.payload()
            return True
        except ValueError:
            return False

    def payload(self):
        if self.gate == "review_ica":
            return {
                "remove": [
                    k for k, it, _, _ in self.items if it.checkState(0) == Qt.Checked
                ]
            }
        choices = {
            i: (
                cb.currentData() or "keep",
                [c for c, it in chs if it.checkState(0) == Qt.Checked],
            )
            for i, _, cb, chs in self.items
        }
        return trial_payload(self.rv.proposal, choices, len(self.data["epochs"]))

    def draw(self, *_):
        if not self.bound:
            return
        self.fig.clear()
        data = self.data
        shared = self.gate == "review_ica" and bool(data.get("cache"))
        self.triad.setVisible(shared)
        self.source_canvas.hide()
        self.canvas.setVisible(not shared)
        self.monitor.hide()
        self.extended.hide()
        note = data.get("note", "")
        if "cache" in data:
            cache = data["cache"]
            v = cache.before * 1e6
            removed = self.payload()["remove"]
            y = cache.after(removed) * 1e6
            reviews = {r["component"]: r for r in self.rv.evidence.get("components", [])}
            protected = [f"IC{k:02}" for k in removed if reviews.get(k, {}).get("alpha_fraction", 0) >= .35
                         and reviews.get(k, {}).get("ocular_corr", 0) < .8]
            if protected:
                note = tr("以下成分含明显 Alpha 活动，请核对后再剔除：{components}", components=", ".join(protected))
            item = self.tree.currentItem()
            position = self.tree.indexOfTopLevelItem(item) if item else -1
            current = self.items[position][0] if position >= 0 else 0
            self.triad.update_selection(removed, current, self.blind.isChecked())
            if self.keys.before:
                y = v
            from ..pipeline.review_preview import continuous_qc
            note += " · " + continuous_qc(v, y, cache.names)
            from scipy.integrate import trapezoid
            from scipy.signal import welch
            name = (self.triad.monitor.currentData() or cache.names)[0]
            channel = cache.names.index(name)
            hz, powers = welch(np.stack((v[channel], y[channel])), fs=data["sf"], nperseg=min(v.shape[1], int(2 * data["sf"])))
            for low, high, label in ((8, 13, "Alpha"), (13, 30, "Beta")):
                band = (hz >= low) & (hz < high)
                if band.sum() > 1:
                    one, two = trapezoid(powers[:, band], hz[band], axis=1)
                    note += f" · {name} {label} {one:.2g} → {two:.2g} µV²"
        elif "epochs" in data and self.items:
            ep = data["epochs"]
            item = self.tree.currentItem()
            if item is not None and item.parent():
                item = item.parent()
            row = max(0, self.tree.indexOfTopLevelItem(item)) if item else 0
            i, _, _, chs = self.items[row]
            anomalies = [c for c, _ in chs]
            names = list(
                dict.fromkeys(
                    anomalies
                    + [
                        n
                        for n in ep.ch_names
                        if ep.get_channel_types(picks=[n]) == ["eeg"]
                    ]
                )
            )[:5]
            y = ep[i : i + 1].get_data(picks=names)[0] * 1e6
            for ax, ch, signal in zip(
                self.fig.subplots(len(names), 1, squeeze=False)[:, 0], names, y
            ):
                ax.plot(
                    ep.times, signal, color="#b56038" if ch in anomalies else "#405c72"
                )
                ax.set_ylabel(ch + " µV")
            note = tr(
                "试次 {n} · 当前分段版本 · 建议通道：{channels}",
                n=i + 1,
                channels="、".join(anomalies) or tr("无"),
            )
        elif data.get("source") and data.get("fit") and self.items:
            from .review_controls import draw_source
            item = self.tree.currentItem()
            position = self.tree.indexOfTopLevelItem(item) if item else -1
            current = self.items[position][0] if position >= 0 else 0
            self.canvas.hide()
            draw_source(self, current)
        elif data.get("figures") and not (self.gate == "review_ica" and self.blind.isChecked()):
            from matplotlib.image import imread

            ax = self.fig.subplots()
            ax.imshow(imread(data["figures"][0]))
            ax.axis("off")
        from .workbench_style import style_canvas

        style_canvas(self.fig, self.w.appearance.tokens)
        if self.gate == "review_autoreject":
            try:
                payload = self.payload()
                drop = len(payload["bad_trials"])
                repair = len(payload["interpolate"])
                note += tr(
                    " · 剔除 {drop} / 修补 {repair} / 保留 {kept}",
                    drop=drop,
                    repair=repair,
                    kept=len(data["epochs"]) - drop - repair,
                )
            except ValueError as e:
                note += " · " + str(e)
        if self.gate=='review_ica':self.grid.sync()
        if self.reject_btn.isEnabled():
            self.sign_btn.setEnabled(self.valid_selection())
        if self.gate == "review_ica":
            removed = len(self.payload()["remove"])
            self.sign_btn.setText(
                (
                    tr("签发 · 剔除 {n} 个", n=removed)
                    if removed
                    else tr("签发 · 全部保留 (remove=[])")
                )
                + (
                    tr("，下一位 →")
                    if self.idx + 1 < len(self.ids)
                    else tr("并继续")
                )
            )
        self.info.setText(note)
        self.canvas.draw_idle()

    def sign(self, reject):
        jid = self.ids[self.idx]
        try:
            token, _, rv = binding(self.w.store, jid, self.gate)
            if token != self.bound:
                raise StaleError(tr("证据已变更，请重新加载"))
            applied = {"pause_after_reject": True} if reject else self.payload()
            rv.decide(
                "reject" if reject else "modify", "user", self.note.text(), applied
            )
            self.w.store.save_review(rv)
            self.w.store.append_event(
                Event(
                    now_iso(),
                    jid,
                    "user",
                    "review." + rv.decision,
                    target=self.gate,
                    detail={"review_id": rv.review_id, "applied": applied},
                )
            )
        except Exception as e:
            QMessageBox.warning(self, tr("未签发"), str(e))
            if isinstance(e, StaleError) or str(e).startswith(STALE_PREFIX):
                self.bound = None
                self.sign_btn.setEnabled(False)
                self.reject_btn.setEnabled(False)
            return
        if not reject:
            self.w.batch_resume.enqueue(jid)
        self.bound = None
        self.w._refresh_chat()
        self.next()

    def next(self):
        self.idx += 1
        self.seq += 1
        self.bound = None
        if self.idx >= len(self.ids):
            self.accept()
            return
        self.note.clear()
        self.section.clear()
        self.load(0)

    def done(self, result):
        self.seq += 1
        self.bound = None
        super().done(result)


def review_jobs(w, ids):
    if ids and not w._independent_preview():
        d = ReviewFlowController(w, ids)
        d.exec()
        d.deleteLater()
