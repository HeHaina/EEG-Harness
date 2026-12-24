# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Read local acquisition headers in workers; only the owning draft receives results."""

from pathlib import Path
from PySide6.QtCore import QObject, Signal, Slot, QRunnable, QThreadPool
from ..i18n import N_, get_lang, tr
from ..io.registry import read_raw
from ..io.bids import find_bids_companions
from ..core.file_inspector import inspect_directory, inspect_file


def primary_paths(paths):
    values = list(dict.fromkeys(Path(p).resolve() for p in paths))
    roots = {p for p in values if p.is_dir()}
    values = [p for p in values if roots.isdisjoint(p.parents)]
    sidecars = set()
    for p in values:
        if p.suffix.lower() == ".vhdr":
            from ..io.companions import signal_companions

            sidecars.update(signal_companions(p))
        if p.name.lower().endswith("_eeg" + p.suffix.lower()):
            sidecars.update(find_bids_companions(p).values())
    return [
        str(p)
        for p in values
        if p not in sidecars
        and (
            p.is_dir()
            or (
                p.is_file()
                and p.suffix.lower()
                in {
                    ".edf",
                    ".bdf",
                    ".fif",
                    ".vhdr",
                    ".cnt",
                    ".gdf",
                    ".set",
                    ".cdt",
                    ".dat",
                    ".eeg",
                    ".raw",
                    ".mat",
                }
            )
        )
    ]


class Signals(QObject):
    update = Signal(object, object, str)


class Probe(QRunnable):
    def __init__(self, key, paths, signals):
        super().__init__()
        self.key, self.paths, self.signals = key, paths, signals

    def run(self):
        def emit(source, fmt=None, details=""):
            self.signals.update.emit(self.key, (source, fmt or {}), details)

        try:
            p = Path(self.paths[0])
            if len(self.paths) > 1 or (
                p.is_dir() and p.suffix.lower() not in {".mff", ".slp"}
            ):
                rows = []
                for selected in map(Path, self.paths):
                    rows.extend(
                        inspect_directory(selected)
                        if selected.is_dir()
                        else [inspect_file(selected)]
                    )
                emit(
                    N_("{readable} 条可读 · {unreadable} 条待检查"),
                    {"readable": sum(r.readable for r in rows), "unreadable": sum(not r.readable for r in rows)},
                    "\n".join(
                        f"{Path(r.path).name}{'：' if get_lang() == 'zh-CN' else ': '}{r.reason or r.object_type}"
                        for r in rows
                    ),
                )
                return
            with read_raw(p, preload=False) as raw:
                sf = raw.info["sfreq"]
                header = {"channels": len(raw.ch_names), "rate": f"{sf:g}"}
                emit(N_("{channels} 导 · {rate} Hz · 正在读取事件…"), header)
                from ..pipeline.intake import inspect

                evidence = inspect(raw, p)
                counts = evidence["counts"]
                names = {str(c) for stream in counts.values() for c in stream}
                emit(
                    N_("{channels} 导 · {rate} Hz · 检出 {count} 类事件标记"),
                    {**header, "count": len(names)},
                    "\n".join(
                        source + ("：" if get_lang() == "zh-CN" else ": ") + str(values)
                        for source, values in counts.items()
                        if values
                    ),
                )
        except Exception as exc:
            emit(N_("体检未完成 · 查看原因"), details=str(exc))


class ChatDrop(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.matches = {}
        self.seq = 0
        self.key = None
        self._result = None
        self.signals = Signals(self)
        self.signals.update.connect(self.updated)

    @property
    def result(self):
        if self._result is None:
            return None
        title, details = self._result
        if isinstance(title, tuple):
            source, fmt = title
            title = tr(source, **fmt)  # i18n: dynamic
        return title, details

    @result.setter
    def result(self, value):
        self._result = value

    def attach(self, paths):
        paths = primary_paths(paths)
        if not paths:
            self.w.statusBar().showMessage(tr("请拖入主记录文件或数据目录"), 5000)
            return
        sid = self.w._ensure_session()
        self.seq += 1
        self.result = (
            (
                (N_("正在扫描记录…"), {})
                if Path(paths[0]).is_dir() or len(paths) > 1
                else (N_("正在读取文件头…"), {})
            ),
            "",
        )
        session = self.w.workspace.sessions.update_draft(
            sid, input=paths[0], worklist_paths=paths if len(paths) > 1 else []
        )
        self.key = sid, self.seq, paths[0], session["draft"]["mount_id"]
        self.w._refresh_chat_summary()
        self.w.chat_input.setFocus()
        if ident := self.w.workspace.sessions.get(sid)["draft"].get("protocol_id"):
            from .protocol_dialog import start_match

            start_match(self, ident, paths)
        QThreadPool.globalInstance().start(Probe(self.key, paths, self.signals))

    @Slot(int,object,object)
    def matched(self,seq,rows,error):
        import json
        key,ident,_=self.matches.pop(seq)
        w=self.w
        if self.key!=key or w.cur_session!=key[0]:return
        sessions=w.workspace.sessions
        draft=sessions.get(key[0])["draft"]
        if draft.get("mount_id")!=key[3] or draft.get("protocol_id")!=ident:return
        if error:
            sessions.add_message(key[0],"agent",tr("方案匹配失败：{error}", error=str(error)))
        else:
            payload=dict(protocol_id=ident,mount_id=key[3],rows=rows)
            sessions.add_message(key[0],"agent",json.dumps(payload,ensure_ascii=False),kind="protocol_preview")
        w._refresh_chat()

    @Slot(object, object, str)
    def updated(self, key, title, details):
        if key != self.key or self.w.cur_session != key[0]:
            return
        if self.w.workspace.sessions.get(key[0])["draft"].get("mount_id") == key[3]:
            self.result = title, details
            self.w._refresh_chat_summary()
