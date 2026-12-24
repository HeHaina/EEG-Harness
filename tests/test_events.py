# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""事件映射与配置覆盖的单元测试。"""
from __future__ import annotations

from eeg_harness.pipeline.runner import deep_merge
from eeg_harness.pipeline.steps import resolve_event_map


def test_event_map_by_name():
    ann = {"Target": 1, "NonTarget": 2, "Start Record": 3}
    assert resolve_event_map(ann, {"Target": 1, "NonTarget": 2}) == {"Target": 1, "NonTarget": 2}


def test_event_map_by_description_code():
    # 临床 BDF：描述就是 "1"/"2"，且 MNE 把它们重映射成 6/7
    ann = {"Start Record": 1, "1": 6, "2": 7, "End Record": 8}
    out = resolve_event_map(ann, {"Target": 1, "NonTarget": 2})
    assert out == {"Target": 6, "NonTarget": 7}


def test_event_map_by_numeric_id():
    # stim 通道派生的映射：id 直接等于码值
    ann = {"condA": 1, "condB": 2}
    out = resolve_event_map(ann, {"Target": 1, "NonTarget": 2}, from_annotations=False)
    assert out == {"Target": 1, "NonTarget": 2}


def test_event_map_annotation_ids_not_matched_by_number():
    # annotation 的 id 是 MNE 重编号的，不能按码值反查
    ann = {"Start Record": 1, "End Record": 2, "15": 4}
    out = resolve_event_map(ann, {"Target": 1, "NonTarget": 2}, warn=lambda m: None)
    assert out == {"15": 4}


def test_event_map_fallback_filters_metadata():
    ann = {"Start Record": 1, "End Record": 2, "Annotation": 3, "15": 4, "88": 5}
    warnings = []
    out = resolve_event_map(ann, {"Target": 1, "NonTarget": 2}, warn=warnings.append)
    assert out == {"15": 4, "88": 5}
    assert warnings and "不匹配" in warnings[0]


def test_event_map_empty():
    assert resolve_event_map({}, {"Target": 1}) == {}


def test_event_map_metadata_only_returns_empty():
    ann = {"Start Record": 1, "End Record": 2}
    out = resolve_event_map(ann, {"Target": 1}, warn=lambda m: None)
    assert out == {}


def test_deep_merge():
    base = {"filter": {"l_freq": 0.1, "h_freq": 30.0}, "epoch": {"tmin": -0.2}, "resample": 250}
    patch = {"filter": {"h_freq": 20.0}, "epoch": {"tmin": -0.5, "tmax": 1.0}}
    out = deep_merge(base, patch)
    assert out["filter"] == {"l_freq": 0.1, "h_freq": 20.0}
    assert out["epoch"] == {"tmin": -0.5, "tmax": 1.0}
    assert out["resample"] == 250
    # 原 dict 不被修改
    assert base["filter"]["h_freq"] == 30.0


def test_deep_merge_list_replaced():
    out = deep_merge({"event_id": {"Target": 1}}, {"event_id": {"Target": "1-T", "NonTarget": "2-NT"}})
    assert out["event_id"] == {"Target": "1-T", "NonTarget": "2-NT"}
