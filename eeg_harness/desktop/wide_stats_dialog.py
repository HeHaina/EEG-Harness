# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Manual wide statistics configuration and shared review dialog."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QTableWidget, QVBoxLayout,
)

from ..application.wide_stats import build_request
from ..i18n import N_, tr
from ..stats.wide_workflow import LAYOUTS, OUTPUTS, TESTS, options

#: Display text for the frozen option codes in ``stats.wide_workflow``: the dict
#: keys are what reaches the plan, these strings are only ever shown. Keep the
#: keys identical to ``TESTS`` / ``OUTPUTS`` there.
_TEST_TEXT = {
    "between": N_("组间 t"),
    "paired": N_("组内配对 t"),
    "anova": N_("混合重复测量 ANOVA"),
}
_OUTPUT_TEXT = {
    "tables": N_("结果表"),
    "figures": N_("检验图"),
    "report": N_("显著性报告"),
}


def _label(table, key):
    """Translated display text for one stable option code."""
    return tr(table[key])  # i18n: dynamic (all table values are registered with N_() above)


class WideStatsDialog(QDialog):
    def __init__(self, parent, *, candidates=(), request=None):
        super().__init__(parent)
        self.setWindowTitle(tr("宽表统计配置"))
        self.resize(780, 640)
        self.request = None
        self.rows = {}
        opts = options(request["options"] if request else {})
        box = QVBoxLayout(self)
        context = QLabel(tr("每人一行；确认两个组码的含义和差值方向。附带列字典时使用其冻结组名。"))
        context.setWordWrap(True)
        box.addWidget(context)
        self.grid = QTableWidget(0, 3)
        self.grid.setHorizontalHeaderLabels([tr("纳入"), tr("输入 CSV"), tr("列名布局")])
        self.grid.horizontalHeader().setStretchLastSection(True)
        self.grid.verticalHeader().hide()
        self.grid.setColumnWidth(0, 52)
        self.grid.setColumnWidth(1, 370)
        self.grid.verticalHeader().setDefaultSectionSize(max(40, self.fontMetrics().height() + 22))
        box.addWidget(self.grid, 1)
        add = QPushButton(tr("添加 CSV…"))
        add.clicked.connect(self.pick_tables)
        box.addWidget(add)
        form = QFormLayout()
        self.group_labels = [QLineEdit(opts["group_labels"][str(i)]) for i in (0,1)]
        for i,edit in enumerate(self.group_labels): form.addRow(tr("组码 {code}", code=i),edit)
        self.direction=QComboBox()
        self.direction.addItem(tr("组 1 减组 0"),[1,0])
        self.direction.addItem(tr("组 0 减组 1"),[0,1])
        self.direction.setCurrentIndex(0 if opts["contrast"]==[1,0] else 1)
        form.addRow(tr("差值方向"),self.direction)
        self.tests = self._choices(_TEST_TEXT, opts["tests"], form, tr("检验"))
        self.outputs = self._choices(_OUTPUT_TEXT, opts["outputs"], form, tr("交付"))
        self.estimator = QComboBox()
        self.estimator.addItem(tr("Student（合并方差）"), "student")
        self.estimator.addItem("Welch", "welch")
        self.estimator.setCurrentIndex(self.estimator.findData(opts["estimator"]))
        form.addRow(tr("组间主口径（同时计算两者）"), self.estimator)
        self.correction = QComboBox()
        self.correction.addItem(tr("BH：每表组间与配对各自一族"), "bh")
        self.correction.addItem(tr("不做多重校正"), "none")
        self.correction.setCurrentIndex(self.correction.findData(opts["correction"]))
        form.addRow(tr("t 检验校正"), self.correction)
        self.gg = QCheckBox(tr("Greenhouse–Geisser（校正自由度）"))
        self.gg.setChecked(opts["gg"])
        form.addRow("ANOVA", self.gg)
        self.alpha = QDoubleSpinBox()
        self.alpha.setDecimals(6)
        self.alpha.setRange(.000001, .999999)
        self.alpha.setSingleStep(.01)
        self.alpha.setValue(opts["alpha"])
        form.addRow(tr("显著性阈值 α"), self.alpha)
        box.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("生成计划并查看设计"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("取消"))
        buttons.accepted.connect(self.submit)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        for item in (request or {}).get("inputs", []):
            self.add_table(item["path"], item["layout"], checked=True)
        for path in candidates:
            self.add_table(path, checked=len(candidates) == 1)
        self.estimator.setEnabled(self.tests["between"].isChecked())
        self.tests["between"].toggled.connect(self.estimator.setEnabled)
        self.gg.setEnabled(self.tests["anova"].isChecked())
        self.tests["anova"].toggled.connect(self.gg.setEnabled)

    @staticmethod
    def _choices(labels, initial, form, title):
        row = QHBoxLayout()
        widgets = {}
        for key in labels:
            widget = widgets[key] = QCheckBox(_label(labels, key))
            widget.setChecked(key in initial)
            row.addWidget(widget)
        row.addStretch(1)
        form.addRow(title, row)
        return widgets

    def add_table(self, path, layout=None, *, checked):
        path = Path(path).resolve()
        if path in self.rows:
            if checked:
                self.rows[path][0].setChecked(True)
            return
        i = self.grid.rowCount()
        self.grid.insertRow(i)
        use = QCheckBox()
        use.setChecked(checked)
        self.grid.setCellWidget(i, 0, use)
        name = QLabel(path.name)
        name.setTextFormat(Qt.PlainText)
        name.setToolTip(str(path))
        self.grid.setCellWidget(i, 1, name)
        shape = QComboBox()
        shape.addItem(tr("请选择布局"), "")
        shape.addItem(tr("侧别_电极"), "side")
        shape.addItem(tr("窗口_侧别_电极"), "window")
        shape.addItem(tr("频段_侧别_电极"), "band")
        shape.addItem(tr("条件 × 电极"), "condition_channel")
        shape.addItem(tr("时间窗 × 电极"), "window_channel")
        shape.addItem(tr("频段 × 电极"), "band_channel")
        shape.addItem(tr("电极"), "channel")
        shape.addItem(tr("标量指标"), "scalar")
        if path.with_suffix(".columns.json").is_file():
            shape.addItem(tr("冻结列字典"),"dictionary")
            layout="dictionary"
            shape.setEnabled(False)
        shape.setCurrentIndex(shape.findData(layout or ""))
        self.grid.setCellWidget(i, 2, shape)
        self.rows[path] = use, shape
        use.toggled.connect(self.sync_labels)
        self.sync_labels()

    def sync_labels(self):
        import json
        selected = [path for path,(box,shape) in self.rows.items()
                    if box.isChecked() and shape.currentData()=="dictionary"]
        labels={}
        if selected:
            try:
                labels=json.loads(selected[0].with_suffix(".columns.json").read_bytes())["group_labels"]
            except (ValueError, KeyError, OSError):
                pass  # The versioned reader will reject this when submitting.
        for i,edit in enumerate(self.group_labels):
            if selected:
                if edit.isEnabled(): edit.setProperty("manualLabel",edit.text())
                edit.setText(labels.get(str(i),tr("未定义")))
            elif not edit.isEnabled():
                edit.setText(edit.property("manualLabel") or tr("组 {index}", index=i))
            edit.setEnabled(not selected)

    def pick_tables(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("添加宽表"), "", "CSV (*.csv)")
        for path in paths:
            self.add_table(path, checked=True)

    def submit(self):
        files = [(path, layout.currentData()) for path, (use, layout) in self.rows.items() if use.isChecked()]
        opts = {"tests": [k for k, v in self.tests.items() if v.isChecked()],
                "outputs": [k for k, v in self.outputs.items() if v.isChecked()],
                "estimator": self.estimator.currentData(), "correction": self.correction.currentData(),
                "gg": self.gg.isChecked(), "alpha": self.alpha.value()}
        try:
            opts["contrast"]=self.direction.currentData()
            if not any(layout=="dictionary" for _,layout in files):
                opts["group_labels"]={str(i):w.text().strip() for i,w in enumerate(self.group_labels)}
            self.request = build_request(files, opts)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, tr("检查统计配置"), str(exc))
            return
        self.accept()


def review_text(proposal):
    from ..stats.wide_workflow import contrast_name
    opts = options(proposal["options"])
    lines = [
        tr("检验：{items}", items="、".join(_label(_TEST_TEXT, key) for key in opts["tests"])),
        tr("交付：{items}", items="、".join(_label(_OUTPUT_TEXT, key) for key in opts["outputs"])),
        tr("α = {alpha}；组间方向 {contrast}，主口径 {estimator}；"
           "t 检验校正：{correction}；ANOVA 自由度：{adjustment}。",
           alpha=f"{opts['alpha']:g}", contrast=contrast_name(opts),
           estimator=opts['estimator'].title(), correction=opts['correction'].upper(),
           adjustment="GG" if opts['gg'] else tr("原始")),
    ]
    if "anova" in opts["tests"]:
        lines.append(tr("ANOVA 的 p 值不做效应间多重校正。"))
    for item in proposal["tables"]:
        levels = " × ".join(f"{key}({', '.join(vals)})" for key, vals in item["factors"].items())
        counts=item.get("group_counts") or {"0":item.get("n_YA"),"1":item.get("n_OA")}
        group_line="，".join(f"{opts['group_labels'][k]}={v}" for k,v in counts.items())
        lines.append(tr("{file}：{groups}；{factors}；{cells} 格。",
                        file=item['file'], groups=group_line, factors=levels, cells=item['cells']))
        if opts["correction"] == "bh":
            lines.append(tr("  BH 家族：组间 {between}；组内配对 {paired}。",
                            between=item['bh_between'], paired=item['bh_paired']))
    if proposal["reference_audit"]:
        lines.append(tr("已冻结参考 CSV；计算后核对结果。"))
    return "\n".join(lines)
