# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Disposable MNE memmaps live outside artifacts, and only the owner cache is cleanable."""

from pathlib import Path
from uuid import uuid4
from contextvars import ContextVar

from ..i18n import tr

ACTIVE = ContextVar("in_locked_batch_worker", default=False)


def directory(root):
    root = Path(root).resolve()
    d = root / "_batches" / "scratch"
    if d.resolve() != d:
        raise ValueError(tr("缓存目录不允许链接或重定向"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def allocate(root):
    p = directory(root) / ("raw-" + uuid4().hex + ".mmap")
    p.touch(exist_ok=False)
    return str(p)


def clean(root):
    import re, sqlite3

    d = directory(root)
    from contextlib import closing

    with closing(
        sqlite3.connect(d.parent / "worker.lock.sqlite", timeout=0)
    ) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        total = 0
        for p in d.iterdir():
            if (
                not re.fullmatch(r"raw-[0-9a-f]{32}\.mmap", p.name)
                or p.resolve() != p
                or not p.is_file()
            ):
                continue
            size = p.stat().st_size
            p.unlink()
            total += size
        return total
