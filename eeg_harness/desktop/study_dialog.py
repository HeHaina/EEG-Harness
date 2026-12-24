# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Desktop entry point for versioned Study stats and the human inference gate."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLineEdit, QListWidget, QListWidgetItem, QSpinBox,
)

from ..agent import stats_plan
from ..application import study_stats
from ..core.identity import identity_candidate
from ..core.study import StudyStore
from ..i18n import get_lang, tr
from ..stats.inference import review
from ..tools.registry import run_study_tool


class _Worker(QThread):
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, parent, work):
        super().__init__(parent)
        self.work = work

    def run(self):
        try:
            self.result.emit(self.work())
        except Exception as exc:
            self.failed.emit(str(exc))


def _formatted(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def feature_parameters(parent, name, defaults):
    """Forms for common spectral operations; preserve advanced JSON specifications."""
    from PySide6.QtWidgets import QInputDialog
    if name == "export_dl":
        return dl_parameters(parent, defaults)
    if name not in {"extract_tfr", "extract_spectral", "extract_connectivity","lmm","extract_mi"}:
        text, ok = QInputDialog.getMultiLineText(parent, tr("分析参数"), tr("高级规格"), _formatted(defaults))
        return json.loads(text) if ok else None
    dlg = QDialog(parent); dlg.setWindowTitle(tr("分析参数"))
    form = QFormLayout(dlg)
    def number(label, value, lo, hi):
        field = QDoubleSpinBox(); field.setDecimals(3); field.setRange(lo,hi); field.setValue(value)
        form.addRow(label, field)
        return field
    def text(label, value):
        field=QLineEdit(value);form.addRow(label,field);return field
    ch=text(tr("通道（逗号分隔）"),", ".join(defaults.get("channels",[]))) if name!="lmm" else None
    if name=="lmm":
        cond=text(tr("条件顺序"),", ".join(defaults["conditions"]))
        cov=text(tr("协变量"),", ".join(defaults.get("covariates",[])))
        filters={k:text(k,str(v) if v is not None else "") for k,v in defaults["filters"].items()}
    if name=="extract_mi":
        spans={k:text(tr("{field} (秒)", field=k),", ".join(map(str,defaults[k]))) for k in ("baseline","task","transition","rebound")}
    if name == "extract_tfr":
        hz = QLineEdit(", ".join(map(str, defaults["freqs"]))); form.addRow(tr("频点 (Hz)，逗号分隔"), hz)
        cycles = number(tr("小波周期数"), defaults["n_cycles"], .001, 1000)
        window=text(tr("统计窗 (ms，起止；留空为全段)"),"")
    elif name in {"extract_spectral","extract_connectivity"}:
        ranges = {k: (number(tr("{band} 下限 (Hz)", band=k),low,.001,10000),
                      number(tr("{band} 上限 (Hz)", band=k),high,.001,10000))
                  for k,(low,high) in defaults["bands"].items()}
        if "threshold" in defaults:
            cutoff = number(tr("网络阈值"), defaults["threshold"], 0, 1)
    advanced = QCheckBox(tr("编辑完整规格（高级）"))
    raw = QPlainTextEdit(_formatted(defaults)); raw.hide()
    advanced.toggled.connect(raw.setVisible)
    for row in range(form.rowCount()):
        for role in (QFormLayout.LabelRole, QFormLayout.FieldRole):
            item = form.itemAt(row, role)
            if item and item.widget():
                advanced.toggled.connect(item.widget().setHidden)
    form.addRow(advanced); form.addRow(raw)
    msg = QLabel(); form.addRow(msg)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); form.addRow(buttons)
    result = {}
    def accept():
        if advanced.isChecked():
            try:
                data = json.loads(raw.toPlainText())
                if not isinstance(data, dict): raise ValueError(tr("规格必须是 JSON 对象"))
            except ValueError as exc:
                msg.setText(str(exc)); return
            result.update(data)
        elif name in {"lmm","extract_mi"}:
            result.update(defaults)
            if name=="lmm":
                result.update(conditions=[k.strip() for k in cond.text().split(",") if k.strip()],
                              covariates=[k.strip() for k in cov.text().split(",") if k.strip()],
                              filters={k:v.text() or None for k,v in filters.items()})
            if name=="extract_mi":
                try:result.update({k:[float(x) for x in w.text().split(",")] for k,w in spans.items()})
                except ValueError:msg.setText(tr("请填写起点和终点（秒）"));return
        elif name == "extract_tfr":
            import math
            try:
                f = [float(x) for x in hz.text().replace("，", ",").split(",")]
            except ValueError:
                f = []
            if not f or not all(math.isfinite(x) and x>0 for x in f) or f != sorted(set(f)):
                msg.setText(tr("请填写从小到大、不重复的正频点。")); return
            result.update(freqs=f, n_cycles=cycles.value())
            if window.text().strip():
                try:
                    lo,hi=map(float,window.text().split(","))
                    if not lo<hi:raise ValueError()
                    result["windows"]={"selected":[lo,hi]}
                except ValueError:msg.setText(tr("请填写递增的起止时刻"));return
        else:
            bands = {k:[lo.value(), hi.value()] for k,(lo,hi) in ranges.items()}
            if any(lo >= hi for lo,hi in bands.values()):
                msg.setText(tr("每个频段的下限须小于上限。")); return
            result["bands"] = bands
            if "threshold" in defaults: result["threshold"] = cutoff.value()
        if not advanced.isChecked() and ch and ch.text().strip():
            result["channels"]=[k.strip() for k in ch.text().split(",")]
        dlg.accept()
    buttons.accepted.connect(accept); buttons.rejected.connect(dlg.reject)
    return result if dlg.exec() == QDialog.Accepted else None


def dl_parameters(parent, defaults, maximum=None):
    from .i18n_qt import install
    from ..i18n import N_

    if maximum is not None and maximum < 1:
        raise ValueError(tr("按被试分折至少需要两位已确认的受试者。"))
    dialog = QDialog(parent)
    dialog.setWindowTitle(tr("按被试导出 DL"))
    form = QFormLayout(dialog)
    channels = QListWidget()
    channels.setMaximumHeight(125)
    for name in defaults["channels"]:
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        channels.addItem(item)
    form.addRow(tr("目标导联"), channels)
    rate = QDoubleSpinBox()
    rate.setDecimals(2)
    rate.setRange(1, 4096)
    rate.setValue(defaults["sfreq"])
    form.addRow(tr("采样率 (Hz)"), rate)
    folds = QSpinBox()
    if maximum == 1:
        folds.setRange(0, 0)
        folds.hide()
        form.addRow(QLabel(tr("仅一位被试，可查验张量，无法按被试分折。")))
    else:
        folds.setRange(2, maximum if maximum is not None else 1000)
        folds.setValue(defaults["folds"])
        caption = tr("被试层交叉验证折数")
        if maximum is not None:
            caption = tr("可选折数：2 至 {max_folds}", max_folds=maximum)
        form.addRow(caption, folds)
    attributes = QComboBox()
    install().bind_combo(attributes, (("trial_channel_zscore", N_("每试次每导联标准化")), ("none", N_("无"))))
    attributes.setCurrentIndex(attributes.findData(defaults.get("normalization", "trial_channel_zscore")))
    form.addRow(tr("归一化"), attributes)
    labels = QTableWidget(len(defaults["labels"]), 2)
    labels.setHorizontalHeaderLabels([tr("条件"), tr("整数标签")])
    labels.horizontalHeader().setStretchLastSection(True)
    labels.setMaximumHeight(160)
    editors = {}
    for row, (condition, label) in enumerate(defaults["labels"].items()):
        name = QTableWidgetItem(condition)
        name.setFlags((name.flags() & ~Qt.ItemIsEditable) | Qt.ItemIsUserCheckable)
        name.setCheckState(Qt.Checked)
        labels.setItem(row, 0, name)
        spin = QSpinBox()
        spin.setRange(-1000000, 1000000)
        spin.setValue(label)
        labels.setCellWidget(row, 1, spin)
        editors[condition] = (name, spin)
    form.addRow(tr("标签映射"), labels)
    hint = QLabel(tr("取消勾选不纳入张量的条件。每个物理试次只能有一个分类标签。"))
    hint.setWordWrap(True)
    form.addRow(hint)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    form.addRow(buttons)
    result = {}

    def accept():
        selected = [channels.item(i).text() for i in range(channels.count()) if channels.item(i).checkState() == Qt.Checked]
        if not selected:
            QMessageBox.information(dialog, tr("按被试导出 DL"), tr("请至少选择一个导联。"))
            return
        mapping = {condition: editor.value() for condition, (flag, editor) in editors.items()
                   if flag.checkState() == Qt.Checked}
        if not mapping:
            QMessageBox.information(dialog, tr("按被试导出 DL"), tr("请至少选择一个条件。"))
            return
        result.update(channels=selected, sfreq=rate.value(), folds=folds.value(), normalization=attributes.currentData(),
                      labels=mapping)
        dialog.accept()

    buttons.accepted.connect(accept)
    buttons.rejected.connect(dialog.reject)
    return result if dialog.exec() else None


class StudyDialog(QDialog):
    def __init__(self, parent, job_id=None, request="", *, job_ids=None):
        super().__init__(parent)
        self.setWindowTitle(tr("研究统计"))
        self.resize(1000, 780)
        self.studies = StudyStore(parent.store)
        self.workspace = getattr(parent, "workspace", None)
        self.session_id = getattr(parent, "cur_session", None)
        self.study_id = None
        self.result = None
        self.worker = None
        self.candidates = {}
        self.selected_jobs = []

        layout = QVBoxLayout(self)
        self.members = QTableWidget(0, 5)
        self.members.setHorizontalHeaderLabels([tr("任务"), tr("登记数据"), tr("被试 ID"),
                                                tr("采集 Session"), tr("组别")])
        self.members.horizontalHeader().setStretchLastSection(True)
        self.members.setMinimumHeight(135)
        requested_jobs = set(job_ids) if job_ids is not None else None
        for job in parent.store.list_jobs():
            jid = job["job_id"]
            if requested_jobs is not None and jid not in requested_jobs:
                continue
            if job["state"] == "running" or not parent.store.load_manifest(jid).by_kind("epochs"):
                continue
            identity = (parent.store.load_config(jid) or {}).get("identity") or {}
            records = (parent.store.load_input_manifest(jid) or {}).get("records") or []
            record_name = records[0]["name"] if records else tr("已登记 Epochs")
            self.selected_jobs.append((jid, record_name))
            self.candidates[jid] = identity
            row = self.members.rowCount()
            self.members.insertRow(row)
            item = QTableWidgetItem(jid)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            selected = jid in requested_jobs if requested_jobs is not None else jid == job_id
            item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
            self.members.setItem(row, 0, item)
            name = QTableWidgetItem(record_name)
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.members.setItem(row, 1, name)
            for column, key in enumerate(("subject_id", "session_id", "group"), start=2):
                self.members.setItem(row, column, QTableWidgetItem(identity.get(key) or ""))
        layout.addWidget(self.members)
        self.snapshots = QComboBox()
        self.snapshots.setMinimumContentsLength(23)
        self.snapshots.addItem(tr("打开已保存的研究"), None)
        for study in self.studies.snapshots():
            self.add_snapshot(study)
        self.snapshots.activated.connect(self.open_snapshot)
        self.refresh_button = self.button(tr("更新到当前 Epochs"), self.refresh_snapshot)
        self.add_row(layout, self.button(tr("导入被试表"), self.import_identity),
                     self.button(tr("确认成员并固定 Epochs"), self.pin), self.snapshots, self.refresh_button)
        self.summary = QLabel(tr("勾选已有 Epochs 的任务，确认每条记录的被试 ID。"))
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.request = QPlainTextEdit(request)
        self.request.setPlaceholderText(tr("描述要测的导联、时间窗和条件对比"))
        self.request.setMaximumHeight(85)
        layout.addWidget(self.request)
        self.add_row(layout, self.button(tr("用模型起草统计请求"), self.draft),
                     self.button(tr("填本地规格模板"), self.template), self.button(tr("提取测量和对比"), self.execute))
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText(tr("可编辑的测量、对比和推断规格"))
        self.editor.textChanged.connect(self.spec_edited)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(tr("统计状态、纳入被试、排除原因及结果"))
        splitter = QSplitter(Qt.Orientation.Horizontal)
        advanced = QCheckBox(tr("高级 · 查看或编辑原始研究规格 JSON"))
        layout.addWidget(advanced)
        splitter.addWidget(self.editor)
        self.editor.hide()
        advanced.toggled.connect(self.editor.setVisible)
        splitter.addWidget(self.output)
        layout.addWidget(splitter, 1)
        self.resolve = QCheckBox(tr("我已处理草稿里的待确认事项"))
        layout.addWidget(self.resolve)
        self.infer_button = self.button(tr("复核并执行推断"), self.infer)
        self.open_figure = self.button(tr("打开对比图"), self.show_figure)
        self.add_row(layout, self.infer_button, self.open_figure, self.button(tr("打开研究文件夹"), self.open_files),
                     self.button(tr("导出研究报告草稿"),self.export_study_report))
        self.explore_button = self.button(tr("生成探索性逐点图（未校正）"), self.explore)
        self.explain_button = self.button(tr("发送汇总结果给模型解释"), self.explain)
        self.anova_button = self.button(tr("复核并执行 RM-ANOVA"), self.confirm_anova)
        self.add_row(layout, self.explore_button, self.explain_button, self.anova_button)
        self.infer_button.setEnabled(False)
        self.open_figure.setEnabled(False)
        self.explore_button.setEnabled(False)
        self.explain_button.setEnabled(False)
        self.anova_button.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.feature_actions = QComboBox()
        for label,name in ((tr("时频与 ITPC"),"extract_tfr"),(tr("静息频谱与熵"),"extract_spectral"),
                           (tr("连接性与网络"),"extract_connectivity"),(tr("运动想象指标"),"extract_mi"),(tr("双 GFP"),"extract_dual_gfp"),
                           (tr("聚类置换"),"cluster_permutation"),(tr("混合效应模型"),"lmm"),
                           (tr("导出 CSV / SPSS"),"export_tables"),(tr("按被试导出 DL"),"export_dl")):
            self.feature_actions.addItem(label,name)
        self.add_row(layout,self.feature_actions,self.button(tr("运行所选分析"),self.feature_action),
                     self.button(tr("浏览已生成的特征或统计图"),self.open_feature),
                     self.button(tr("将研究结果加入报告"),self.select_material))

    def export_study_report(self):
        if not self.study_id:return self._error(tr("请先固定研究成员"))
        from ..report.study_bundle import StudyBundle
        from ..report.render_docx import render_docx
        path,_=QFileDialog.getSaveFileName(self,tr("群体科研草稿"),self.study_id+".docx","Word (*.docx)")
        if path:
            try:
                from pathlib import Path
                bundle=StudyBundle.from_study(self.studies,self.study_id)
                render_docx(bundle,path);bundle.save(Path(path).with_suffix(".bundle.json"))
            except Exception as exc:self._error(str(exc))

    def select_material(self):
        from PySide6.QtWidgets import QInputDialog
        sid = self.study_id
        if not sid: return
        choices = [o["id"] for kind in ("RT","MT") for o in self.studies.list(sid,kind)]
        choices += [p.parent.name for p in (self.studies.root/sid/"exports").glob("*/X.npy")]
        if not choices:
            self._error(tr("请先生成指标、统计结果或 DL 导出。")); return
        source,ok = QInputDialog.getItem(self,tr("加入报告"),tr("指标、统计结果或 DL 导出"),choices,0,False)
        if ok:
            self._start(lambda:run_study_tool(self.studies,"feature_report_material",sid,source_id=source),
                        self.parent().add_viewer_payload_to_report)

    def open_feature(self):
        if not self.study_id: return
        path,_ = QFileDialog.getOpenFileName(self,tr("选择特征张量或聚类结果"),
                    str(self.studies.root/self.study_id),tr("特征与统计 (tensor.npz RT-*.json)"))
        if path:
            from .viewers import create_viewer,ViewerDialog
            host = self.parent()
            try:
                panel = create_viewer(path,job_id=host.cur,store=host.store,
                                      report_callback=host.add_viewer_payload_to_report)
                ViewerDialog(panel,self).exec()
            except (OSError,ValueError) as exc:
                self._error(str(exc))

    def feature_action(self):
        from PySide6.QtWidgets import QInputDialog
        sid = self.study_id
        if not sid:
            self._error(tr("请先固定研究成员。"))
            return
        name = self.feature_actions.currentData()
        cond = sorted({c for r in self.overview["records"] for c in r["condition_counts"]})
        channels = self.overview["eeg_channels_shared"]
        if not cond or not channels:
            self._error(tr("研究没有可用的条件或共享 EEG 导联。"))
            return
        bands = {"theta":[4,8],"alpha":[8,13],"beta":[13,30]}
        params = {}
        if name in {"cluster_permutation","lmm","export_tables"}:
            tables = [o["id"] for o in self.studies.list(sid,"MT")]
            if not tables:
                self._error(tr("请先提取指标。")); return
            table,ok = QInputDialog.getItem(self,tr("选择输入"),tr("指标长表"),tables,0,False)
            if not ok: return
            params["table_id"] = table
        if name == "export_tables":
            fmt,ok = QInputDialog.getItem(self,tr("导出宽表"),tr("格式"),["xlsx","sav"],0,False)
            if not ok: return
            if fmt == "sav":
                try:
                    import pyreadstat
                except ImportError:
                    if QMessageBox.question(self,tr("缺少 pyreadstat"),tr("无法生成原生 SAV。改导 XLSX？"),
                                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                        return
                    fmt="xlsx"
            template,ok=QInputDialog.getText(self,tr("测量列名"),tr("留空自动命名；或填写模板，例如 {{method}}_{{condition}}_{{roi}}"))
            if not ok: return
            params.update(output_format=fmt,name_template=template.strip())
        if name not in {"export_tables","extract_dual_gfp"}:
            first = (self.studies.get(sid,table,"MT")["payload"]["rows"][0]
                     if name=="lmm" else {})
            defaults = {"extract_tfr":{"freqs":[6,8,10,12,16,20],"n_cycles":3},
                "extract_mi":{"channels":["C3","C4"],"baseline":[-.9,-.1],"task":[.2,1.5],"transition":[1.5,2.5],"rebound":[2.5,3.8]},
                "extract_spectral":{"bands":bands},"extract_connectivity":{"bands":bands,"threshold":0.5},
                "cluster_permutation":{"mode":"time","method":"evoked_gfp","weights":{cond[0]:1},
                                       "seed":42,"permutations":1024,"threshold":2.5},
                "lmm":{"conditions":cond,"filters":{k:first[k] for k in ("method","roi","band","window_name")
                                                    if k in first}},
                "export_dl":{"channels":channels,"sfreq":128,"labels":{c:i for i,c in enumerate(cond)},
                             "folds":min(5,self.overview["subject_count"]),"normalization":"trial_channel_zscore"}}
            try:
                params["spec"] = dl_parameters(self, defaults[name], self.overview["subject_count"]) if name == "export_dl" else feature_parameters(self, name, defaults[name])
            except ValueError as exc: self._error(str(exc)); return
            if params["spec"] is None: return
        def done(out):
            if name == "export_dl" and out.get("directory"):
                from pathlib import Path
                if QMessageBox.question(self, tr("按被试导出 DL"), tr("导出完成。现在在工作台查验张量？")) == QMessageBox.Yes:
                    self.parent().open_path_viewer(str(Path(out["directory"]) / "export_manifest.json"), embed=True, standalone=True)
                    from PySide6.QtCore import QTimer
                    QTimer.singleShot(60, self.accept)
            if out.get("type")=="DC":
                self.output.setPlainText(_formatted(out["payload"]))
                if QMessageBox.question(self,tr("确认统计设计"),_formatted(out["payload"])+"\n"+tr("按此版本执行？"))!=QMessageBox.Yes:
                    return
                rv = review(self.studies,sid,out["id"],"accept")
                from PySide6.QtCore import QTimer
                def launch():
                    if self.worker.isRunning():
                        QTimer.singleShot(25,launch); return
                    self._start(lambda:run_study_tool(self.studies,"fit_feature_model",sid,
                                check_id=out["id"],review_id=rv["id"]),done)
                QTimer.singleShot(0,launch)
            else:
                self.output.setPlainText(_formatted({tr("对象"):out.get("id"),tr("导出目录"):out.get("directory"),
                    tr("指标行数"):len(out.get("payload",{}).get("rows",[])),
                    tr("结果"):out.get("payload",{}).get("rows",[]) if out.get("type")=="RT" else None,
                    tr("特征文件"): [str(self.studies.root/sid/"features"/ref/"tensor.npz")
                               for ref in out.get("payload",{}).get("features",[])]}))
        tool = name
        if name in ("cluster_permutation","lmm"):
            params["model"] = name; tool = "check_feature_design"
        self._start(lambda:run_study_tool(self.studies,tool,sid,**params),done)

    def button(self, title, action):
        button = QPushButton(title)
        button.clicked.connect(action)
        return button

    @staticmethod
    def add_row(layout, *widgets):
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        layout.addLayout(row)

    def spec_edited(self):
        self.resolve.setChecked(False)
        self.infer_button.setEnabled(False)
        self.explore_button.setEnabled(False)
        self.explain_button.setEnabled(False)
        self.anova_button.setEnabled(False)

    def add_snapshot(self, study):
        sid = study["id"]
        if self.snapshots.findData(sid) == -1:
            n = len(study["payload"]["members"])
            self.snapshots.addItem(tr("{sid} · {n} 条记录", sid=sid, n=n), sid)

    def _start(self, work, done):
        if self.worker and self.worker.isRunning():
            return
        self.setEnabled(False)
        self.worker = _Worker(self, work)
        self.worker.result.connect(done)
        self.worker.failed.connect(self._error)
        self.worker.finished.connect(lambda: self.setEnabled(True))
        self.worker.start()

    def _error(self, detail):
        self.summary.setText(detail)
        self.output.setPlainText(detail)

    def reject(self):
        if not self.worker or not self.worker.isRunning():
            super().reject()

    def import_identity(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("导入被试表"), "", "CSV (*.csv)")
        if not path:
            return
        try:
            for row, (jid, filename) in enumerate(self.selected_jobs):
                candidate = identity_candidate(filename, path)
                if candidate:
                    self.candidates[jid] = candidate
                    for column, key in enumerate(("subject_id", "session_id", "group"), start=2):
                        self.members.item(row, column).setText(candidate.get(key) or "")
        except (OSError, ValueError) as exc:
            self._error(str(exc))

    def pin(self):
        members = []
        for row, (jid, _) in enumerate(self.selected_jobs):
            if self.members.item(row, 0).checkState() != Qt.CheckState.Checked:
                continue
            identity = {key: self.members.item(row, column).text()
                        for column, key in enumerate(("subject_id", "session_id", "group"), start=2)}
            identity["covariates"] = self.candidates[jid].get("covariates", {})
            task = (self.studies.jobs.load_config(jid) or {}).get("task")
            members.append({"job_id": jid, "identity": identity, "task": task})
        self._start(lambda: self._summarize(self.studies.create(members)), self._display_study)

    def _revisions(self, study):
        if not self.workspace or not self.session_id or study["payload"].get("design"):
            return {}
        session = self.workspace.sessions.get(self.session_id)
        return study_stats.adopted_revisions(self.studies.jobs, session, study["payload"]["members"])

    def _summarize(self, study, previous=None):
        sid = study["id"]
        stale = self.studies.stale(sid)
        revisions = self._revisions(study)
        stale.extend(job for job in revisions if job not in stale)
        changes = []
        if previous:
            prior = {m["job_id"]: m for m in previous["payload"]["members"]}
            for member in study["payload"]["members"]:
                job = member["job_id"]
                before = prior.get(job)
                if not before or before["epochs_artifact_id"] != member["epochs_artifact_id"]:
                    changes.append({key: member.get(key) for key in (
                        "subject_id", "task", "job_id", "epochs_artifact_id", "review_ref")})
        return study, study_stats.overview(self.studies, sid), stale, changes

    def _display_study(self, value):
        study, self.overview, stale, changes = value
        self.study_id = sid = study["id"]
        self.add_snapshot(study)
        self.snapshots.setCurrentIndex(self.snapshots.findData(sid))
        self.infer_button.setEnabled(False)
        self.open_figure.setEnabled(False)
        self.explore_button.setEnabled(False)
        self.explain_button.setEnabled(False)
        self.anova_button.setEnabled(False)
        self.refresh_button.setEnabled(True)
        self.result = None
        conditions = sorted({c for r in self.overview["records"] for c in r["condition_counts"]})
        detail = (
            tr(" · 疑似重复记录，请核对成员") if self.overview["duplicate_candidates"] else
            tr(" · 已过期，研究仍指向原 Epochs") if stale else
            tr(" · 条件 {conditions}", conditions=("、" if get_lang() == "zh-CN" else ", ").join(conditions))
        )
        self.summary.setText(tr("{subjects} 名被试 · {records} 条记录{detail}",
                                subjects=self.overview["subject_count"],
                                records=self.overview["record_count"], detail=detail))
        self.output.setPlainText(_formatted({
            tr("重复记录"): study["payload"]["duplicates"], tr("已更新的任务"): changes or stale,
            tr("各任务被试数"): self.overview["subjects_by_task"],
            tr("已保存的对比"): self.overview["contrasts"],
            tr("已保存的推断结果"): [r["payload"].get("rows",r["id"]) for r in self.studies.list(sid, "RT")],
        }))

    def open_snapshot(self):
        sid = self.snapshots.currentData()
        if sid:
            self._start(lambda: self._summarize(self.studies.load(sid)), self._display_study)

    def refresh_snapshot(self):
        sid = self.study_id
        if sid:
            def refresh():
                previous = self.studies.load(sid)
                updated = self.studies.refresh(sid, replacements=self._revisions(previous))
                return self._summarize(updated, previous)
            self._start(refresh, self._display_study)

    def draft(self):
        sid, text = self.study_id, self.request.toPlainText().strip()
        if not sid or not text:
            self._error(tr("请先固定研究成员并填写统计请求。"))
            return
        self._start(lambda: stats_plan.draft(self.studies, sid, text), self._display_draft)

    def _display_draft(self, result):
        self.editor.setPlainText(_formatted(result["draft"]))
        self.output.setPlainText(_formatted(result["validation"]))

    def template(self):
        if not self.study_id or self.overview["duplicate_candidates"]:
            self._error(tr("请先固定无重复的研究成员。"))
            return
        conditions = sorted({c for r in self.overview["records"] for c in r["condition_counts"]})
        # 规格文本会随分析规格落盘，保持源语言，避免界面语言污染产物。
        self.editor.setPlainText(_formatted({"measure": {
            "conditions": conditions, "rois": {}, "windows": [],
            "method": "mean", "window_rule": "nearest_closed", "min_trials": 15},
            "questions": ["填写 ROI 导联和时间窗。如需比较，加入 contrast 权重定义。"]}))

    def execute(self):
        if not self.study_id:
            self._error(tr("请先固定研究成员。"))
            return
        try:
            request = json.loads(self.editor.toPlainText())
            if isinstance(request, dict) and self.resolve.isChecked():
                request.pop("questions", None)
        except ValueError as exc:
            self._error(str(exc))
            return
        sid = self.study_id
        self._start(lambda: study_stats.execute_request(self.studies, sid, request), self._display_result)

    def _display_result(self, result):
        self.result = result
        status = result["status"]
        labels = {
            "needs_input": tr("ERP 已交付，推断待确认") if result.get("contrast_id") else tr("统计请求待确认"),
            "incompatible": tr("推断不可用"),
            "descriptive_only": tr("描述性 ERP 已交付"),
            "awaiting_stats_decisions": tr("ERP 已交付，推断待人工确认"),
            "measurements_delivered": tr("ERP 指标已交付"),
        }
        self.summary.setText(labels.get(status, status) + " " + " ".join(result.get("reasons", [])))
        self.infer_button.setEnabled(status == "awaiting_stats_decisions")
        self.anova_button.setEnabled(status == "awaiting_anova_review")
        self.open_figure.setEnabled(bool(result.get("figure")))
        self.explore_button.setEnabled(bool(result.get("contrast_id")) and self.overview["subject_count"] > 1)
        self.explain_button.setEnabled(False)
        output = dict(result)
        if result.get("contrast_id"):
            output[tr("对比值")] = self.studies.get(self.study_id, result["contrast_id"], "CT")["payload"]["rows"]
        if result.get("design_check_id"):
            output[tr("设计校验")] = self.studies.get(self.study_id, result["design_check_id"], "DC")["payload"]
        self.output.setPlainText(_formatted(output))

    def infer(self):
        if not self.result or self.result["status"] != "awaiting_stats_decisions":
            return
        sid, cid = self.study_id, self.result["design_check_id"]
        check = self.studies.get(sid, cid, "DC")["payload"]
        family = check["family"]
        spec = self.studies.get(sid, self.result["inference_id"], "IS")["payload"]
        prompt = (f"{spec['test']} · {spec['alternative']} · α = {spec['alpha']}\n"
                  + tr("{testable} 项可检验 / 预设家族 {planned} 项 · {correction}",
                       testable=family["testable"], planned=family["planned"], correction=family["correction"])
                  + "\n" + tr("完整纳入和排除清单在设计校验中。确认按此版本执行？"))
        if QMessageBox.question(self, tr("确认研究推断"), prompt) != QMessageBox.StandardButton.Yes:
            return

        def execute():
            consent = review(self.studies, sid, cid, "accept")
            return run_study_tool(self.studies, "run_inference", sid, check_id=cid, review_id=consent["id"])

        self._start(execute, self._display_inference)

    def confirm_anova(self):
        if not self.result or self.result["status"] != "awaiting_anova_review":
            return
        sid = self.study_id
        metric_id = self.result["metric_table_id"]
        design = self.result["anova_pending"]
        if QMessageBox.question(
                self, tr("确认 RM-ANOVA 设计"),
                tr("{test} · 被试内因素：{within}", test=design["test"], within=", ".join(design["within"]))
                + (tr(" · 组间因素：{between}", between=", ".join(design["between"])) if design["between"] else "")
                + tr(" · 校正：{correction}", correction=design["correction"])
                + "\n" + tr("确认按此版本执行？")
        ) != QMessageBox.StandardButton.Yes:
            return

        def execute():
            consent = study_stats.approve_anova(self.studies, sid, metric_id, design, "accept")
            return run_study_tool(self.studies, "run_anova", sid, metric_table_id=metric_id,
                                  design=design, review_id=consent["id"])

        self._start(execute, lambda result: self._display_anova(result))

    def _display_anova(self, result):
        self.result["anova_id"] = result["id"]
        self.summary.setText(tr("RM-ANOVA 已交付"))
        self.output.setPlainText(_formatted(result["payload"]))

    def _display_inference(self, result):
        self.result["result_id"] = result["id"]
        self.summary.setText(tr("ERP 与推断结果已交付"))
        self.output.setPlainText(_formatted(result))
        self.explain_button.setEnabled(True)

    def explore(self):
        sid, contrast_id = self.study_id, self.result["contrast_id"]

        def execute():
            points = run_study_tool(self.studies, "exploratory_pointwise", sid, contrast_id=contrast_id)
            return run_study_tool(self.studies, "plot_study_contrast", sid, contrast_id=contrast_id,
                                  exploratory_id=points["id"])

        def display(figure):
            self.result["figure"] = figure
            self.open_figure.setEnabled(True)
            self.show_figure()

        self._start(execute, display)

    def explain(self):
        sid, result_id = self.study_id, self.result["result_id"]
        self._start(lambda: stats_plan.explain_result(self.studies, sid, result_id),
                    lambda text: self.output.appendPlainText(
                        "\n" + tr("模型解释 · 草稿 · 待签署 · 责任签核人：待签核") + "\n" + text))

    def show_figure(self):
        if self.result and self.result.get("figure"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.result["figure"]["path"]))

    def open_files(self):
        if self.study_id:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.studies.root / self.study_id)))
