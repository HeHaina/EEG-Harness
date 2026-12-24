# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Local evidence and confirmed event/channel decisions for Raw jobs."""

from ..i18n import tr
from ..intake.profiler import _health, channel_type, coordinate_evidence, ensure_eeg_montage
from collections import Counter
import json
import re
import math
from statistics import median


def isi_summary(rows, sfreq, window_s=None):
    """Intervals between adjacent observed markers, without altering any marker."""
    samples = sorted(int(sample) for _, sample in rows)
    gaps = [(b-a)/sfreq for a,b in zip(samples,samples[1:])]
    return {"min_isi_ms":min(gaps)*1000 if gaps else None,
            "median_isi_ms":median(gaps)*1000 if gaps else None,
            "bounce_pairs":sum(g < .05 for g in gaps),
            "large_gaps_s":[{"from_sample":a,"to_sample":b,"seconds":g}
                            for a,b,g in zip(samples,samples[1:],gaps) if g>15],
            "overlap_pairs":sum(g < window_s for g in gaps) if window_s is not None else None}

def streams(raw, source_path=None):
    import mne
    ann = [(str(d), round(float(t - raw.first_time) * raw.info["sfreq"]) + raw.first_samp)
           for d, t in zip(raw.annotations.description, raw.annotations.onset)
           if not re.match(r'(?i)^(BAD|EDGE|boundary$|Start Record|End Record|["]event["])', str(d))]
    result = {"annotations": ann}
    for ch, kind in zip(raw.ch_names, raw.get_channel_types()):
        if channel_type(ch, kind) == "stim":
            result[f"stim:{ch}"] = [(str(code), int(s)) for s, _, code in
                                     mne.find_events(raw, stim_channel=ch, shortest_event=1, verbose="ERROR")]
    paths = _companions(raw, source_path)
    if "events" in paths:
        from ..io.bids import read_bids_events
        result["bids:events.tsv"] = read_bids_events(paths["events"], raw.info["sfreq"], raw.first_samp)
    return result


def _companions(raw, source_path):
    from ..io.bids import find_bids_companions
    source = source_path or next(iter(getattr(raw, "filenames", ())), None)
    return find_bids_companions(source) if source else {}


def inspect(raw, source_path=None):
    from ..io.bids import read_bids_bad_channels
    paths = _companions(raw, source_path)
    sources = streams(raw, source_path)
    samples = {key: {} for key in sources}
    for key, rows in sources.items():
        for code, sample in rows:
            samples[key].setdefault(code, []).append(sample)
    counts = {key: dict(Counter(code for code, _ in rows)) for key, rows in sources.items()}
    comparisons = {}
    tolerance = max(1, round(raw.info["sfreq"] * .002))
    for key in sources:
        if key == "annotations":
            continue
        comparison = {}
        for code in sorted(set(counts[key]) | set(counts["annotations"])):
            a = sorted(samples["annotations"].get(code, []))
            b = sorted(samples[key].get(code, []))
            i = j = matched = 0
            while i < len(a) and j < len(b):
                delta = b[j] - a[i]
                if abs(delta) <= tolerance:
                    matched += 1
                    i += 1
                    j += 1
                elif delta < 0:
                    j += 1
                else:
                    i += 1
            comparison[code] = {"annotations": len(a), "stim": len(b), "matched": matched}
        comparisons[key] = comparison
    channels = [{"name": row["name"], "type": row["kind"], "suggested": row["normalized"],
                 "drop_reason": row["drop_reason"]} for row in _health(raw)]
    adjustments = {row["name"]: row["type"] for row, header in zip(channels, raw.get_channel_types())
                   if row["type"] != header}
    return {**coordinate_evidence(raw.info), "channel_types": adjustments, "bids_bad_channels": read_bids_bad_channels(paths["channels"]) if "channels" in paths else [], "counts": counts, "comparisons": comparisons, "tolerance_samples": tolerance,
            "isi":{key:isi_summary(rows,raw.info["sfreq"]) for key,rows in sources.items()},
            "duration_s": raw.n_times / raw.info["sfreq"],
            "first_sample": raw.first_samp, "sample_rate": raw.info["sfreq"],
            "channels": channels, "streams": sources}


def sequence_evidence(evidence, rule):
    """Match explicitly declared consecutive event codes; lock to the last sample."""
    src=rule.get("source")
    patterns={str(code) for codes in rule.get("conditions",{}).values() for code in codes if ">" in str(code)}
    if not patterns or src not in evidence["streams"]:return
    rows=sorted(evidence["streams"][src],key=lambda item:item[1])
    original=[str(code) for code,_ in rows]
    for pattern in sorted(patterns):
        sequence=[p.strip() for p in pattern.split(">")]
        if pattern in original or not all(sequence):raise ValueError(tr("连续事件规则与原事件名冲突"))
        hits=[(pattern,rows[i][1]) for i in range(len(sequence)-1,len(rows)) if original[i+1-len(sequence):i+1]==sequence]
        evidence["streams"][src].extend(hits)
        if hits:evidence["counts"][src][pattern]=len(hits)

def suggested(evidence, config):
    preferred = "annotations" if evidence["counts"]["annotations"] else next(
        (k for k, counts in evidence["counts"].items() if counts), "annotations")
    return {"source": "bids:events.tsv" if evidence["counts"].get("bids:events.tsv") else preferred, "conditions": {},
            "rename": {r["name"]: r["suggested"] for r in evidence["channels"]
                       if r["name"] != r["suggested"] and r["type"] == "eeg" and not r.get("drop_reason") and r["name"] not in evidence.get("bids_bad_channels", [])},
            "drop": [r["name"] for r in evidence["channels"] if r.get("drop_reason") or r["type"] == "stim" or r["name"] in evidence.get("bids_bad_channels", [])],
            **(config.get("intake") or {})}


def template_mapping(values):
    """Normalize condition definitions from previous exports."""
    if values.get("event_select") and values.get("event_names"):
        descriptions = {str(e["id"]): str(e["name"]) for e in values.get("events", [])
                        if isinstance(e, dict) and "id" in e and "name" in e}
        result = {}
        for codes, names in zip(values["event_select"], values["event_names"]):
            name = names[0] if isinstance(names, list) and names else names
            if name:
                result[str(name)] = [descriptions.get(str(c), str(c)) for c in codes]
        return result
    keys = values.get("events_dict") or values.get("event_dict") or values.get("condition_tokens") or {}
    result = {}
    for marks, name in keys.items():
        result.setdefault(str(name), []).extend(re.split(r"[\s,;]+", str(marks).strip()))
    return result


def validate(decision, evidence, *, allow_continuous: bool = False):
    if (not isinstance(decision, dict)
            or set(decision) - {"bad_intervals_s","rules","contrast"} != {"source", "conditions", "rename", "drop"}):
        raise ValueError(tr("需提供 source、conditions、rename、drop 四项"))
    source = decision["source"]
    continuous = source == "continuous" and (bool(evidence.get("continuous_windows")) or allow_continuous)
    if not continuous and (not isinstance(source, str) or not evidence["counts"].get(source)):
        raise ValueError(tr("锁时来源没有可用事件"))
    counts = evidence["counts"].get(source,{})
    cond = decision["conditions"]
    rules=decision.get("rules",[])
    if not isinstance(rules,list) or (continuous and rules):
        raise ValueError(tr("配对规则仅适用于事件锁时分段"))
    if not isinstance(cond, dict) or (not cond and not rules and not continuous) or (cond and continuous):
        raise ValueError(tr("请定义锁时事件到实验条件的映射"))
    for name, codes in cond.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(codes, list)
                or not codes or any(not isinstance(c, (str, int)) or str(c) not in counts for c in codes)):
            raise ValueError(tr("条件 {name} 包含该来源不存在的事件码", name=name))
    used=set(cond)
    for rule in rules:
        if not isinstance(rule,dict) or set(rule)-{"name","anchor","follow","window_s","stop_at","mode","response_codes"}:
            raise ValueError(tr("未知的配对规则字段"))
        name=rule.get("name")
        if not isinstance(name,str) or not name.strip() or name in used or rule.get("mode","first")!="first":
            raise ValueError(tr("配对条件须有唯一名称，且取首次反应"))
        used.add(name)
        for key in ("anchor","follow","stop_at","response_codes"):
            codes=rule.get(key,[])
            if not isinstance(codes,list) or any(type(c) not in (int,str) or not str(c).strip() for c in codes):
                raise ValueError(tr("{name}：{key} 需要事件码列表", name=name, key=key))
            if key in ("anchor","follow") and not codes:raise ValueError(tr("须指定锚点和正确反应码"))
        if not any(str(c) in counts for c in rule["anchor"]):raise ValueError(tr("{name}：当前来源未发现锚点", name=name))
        follow=set(map(str,rule["follow"]))
        if "response_codes" in rule and not follow<=set(map(str,rule["response_codes"])):
            raise ValueError(tr("反应类别须包含全部正确反应码"))
        if follow & set(map(str,rule.get("stop_at",[])+rule["anchor"])):
            raise ValueError(tr("正确反应码与试次边界冲突"))
        w=rule.get("window_s")
        if not isinstance(w,list) or len(w)!=2 or not all(type(v) in (int,float) and math.isfinite(v) for v in w) or not 0<=w[0]<w[1]:
            raise ValueError(tr("反应窗须为递增的非负秒数"))
    if "contrast" in decision:
        contrast = decision["contrast"]
        pair = contrast.get("conditions") if isinstance(contrast, dict) else None
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or not all(isinstance(c, str) and c in used for c in pair)
                or not isinstance(contrast.get("name"), str) or not contrast["name"].strip()):
            raise ValueError(tr("差异波须选择两个不同的已定义条件，并填写名称"))
    rename, drop = decision["rename"], decision["drop"]
    channels = {r["name"]: r["type"] for r in evidence["channels"]}
    if not isinstance(rename, dict) or not isinstance(drop, list) or any(
            not isinstance(ch, str) or ch not in channels for ch in drop):
        raise ValueError(tr("删除列表必须由真实通道名称组成"))
    if any(k not in channels or k in drop or not isinstance(v, str) or not v.strip()
           for k, v in rename.items()):
        raise ValueError(tr("重命名必须引用保留的真实通道"))
    names = [rename.get(ch, ch) for ch in channels if ch not in drop]
    if len({ch.casefold() for ch in names}) != len(names):
        raise ValueError(tr("标准化后通道名称冲突"))
    if not any(kind == "eeg" and ch not in drop for ch, kind in channels.items()):
        raise ValueError(tr("必须保留 EEG 通道"))
    intervals = decision.get("bad_intervals_s", [])
    if not isinstance(intervals, list) or any(
            not isinstance(pair, list) or len(pair) != 2
            or not all(type(x) in (int, float) and math.isfinite(x) for x in pair)
            or not 0 <= pair[0] < pair[1] <= evidence["duration_s"] for pair in intervals):
        raise ValueError(tr("坏区间必须是记录范围内的起止时间（秒）"))
    return decision


def classify(rows, decision, sfreq):
    """Pair on the continuous timeline. The first response consumes the opportunity, even if wrong or early."""
    from itertools import groupby
    groups=[(s,{str(code) for code,_ in items}) for s,items in groupby(
        sorted(rows,key=lambda x:x[1]),key=lambda x:x[1])]
    labels = {}
    for name, codes in decision["conditions"].items():
        for code in codes:
            labels.setdefault(str(code), []).append(name)
    by_sample = {}
    details={}; tallies={}; candidates=set()
    for i,(sample,codes) in enumerate(groups):
        names=set().union(*(labels.get(c,[]) for c in codes))
        if names:candidates.add(sample)
        for rule in decision.get("rules",[]):
            anchors=set(map(str,rule["anchor"]))
            if not anchors & codes:continue
            candidates.add(sample)
            stop=anchors | set(map(str,rule.get("stop_at",[])))
            targets=set(map(str,rule["follow"]))
            family=set(map(str,rule.get("response_codes",[])))
            lo,hi=rule["window_s"];status="missing";response=None;rt=None
            for j in range(i+1,len(groups)):
                after,markers=groups[j];dt=(after-sample)/sfreq
                if dt>hi:status="timeout";break
                if stop & markers:status="trial_boundary";break
                hits=markers & family if family else markers
                if not hits:continue
                rt=dt*1000;response=",".join(sorted(hits))
                status=("ambiguous" if len(hits)!=1 else "early" if dt<lo else
                        "matched" if hits<=targets else "wrong")
                break
            name=rule["name"]
            if status=="matched":names.add(name)
            tallies.setdefault(name,Counter())[status]+=1
            details.setdefault(sample,{})[name]=dict(status=status,response_code=response,rt_ms=rt)
        if names:by_sample[sample]=names
    return by_sample,details,{"candidate_anchors":len(candidates),"excluded_before_epoching":len(candidates)-len(by_sample),
                             "rule_outcomes":{k:dict(v) for k,v in tallies.items()}}


def condition_trial_evidence(evidence, decision, memberships, pairs, epochs):
    """Relate confirmed rules and physical sample positions to MNE trial selection."""
    from .overlap_epochs import EVENT_UID_COLUMN, metadata_column

    rows = evidence["streams"][decision["source"]]
    raw_counts = Counter(str(code) for code, _ in rows)
    code_samples = {}
    for code, sample in rows:
        code_samples.setdefault(str(code), set()).add(int(sample))
    rules = {name: tuple(map(str, codes)) for name, codes in decision["conditions"].items()}
    rules.update({rule["name"]: tuple(map(str, rule["anchor"])) for rule in decision.get("rules", [])})
    samples = sorted(memberships)
    if len(samples) != len(epochs.drop_log):
        raise ValueError(tr("锚点与分段记录无法逐项核对"))
    uids = metadata_column(epochs, EVENT_UID_COLUMN)
    selected = {int(ordinal): str(uid) for ordinal, uid in zip(epochs.selection, uids)}
    physical = [{"sample": int(sample), "trial_index": index, "uid": selected.get(index),
                 "conditions": sorted(memberships[sample]), "drop_reasons": list(epochs.drop_log[index])}
                for index, sample in enumerate(samples)]
    conditions = {}
    for name, codes in rules.items():
        anchors = sorted(set().union(*(code_samples.get(code, set()) for code in codes)))
        matched = [trial for trial in physical if name in trial["conditions"]]
        conditions[name] = {"raw_markers": sum(raw_counts[code] for code in set(codes)),
                            "anchor_samples": anchors,
                            "unmatched": [{"sample": sample, "outcome": pairs.get(sample, {}).get(name, {}).get("status", "unmatched")}
                                          for sample in anchors if name not in memberships.get(sample, ())],
                            "matched": len(matched),
                            "shared": sum(len(trial["conditions"]) > 1 for trial in matched),
                            "initial_kept": sum(trial["uid"] is not None for trial in matched)}
    return {"schema_version": 1, "source": decision["source"], "conditions": conditions, "trials": physical}


def annotate(raw, evidence, decision, *, include_intervals=False, allow_continuous=False):
    import mne
    validate(decision, evidence, allow_continuous=allow_continuous)
    if decision["source"] == "continuous" and evidence.get("continuous_only"):
        # Preserve the original annotation labels, durations and timing when no
        # event locking is requested. MNE stores onsets relative to first_time.
        boundaries = {str(s): "BAD_boundary" for s in raw.annotations.description
                      if str(s).casefold() == "boundary"}
        if boundaries:
            raw.annotations.rename(boundaries)
        if include_intervals:
            for lo, hi in decision.get("bad_intervals_s", []):
                raw.annotations.append(raw.first_time + lo, hi - lo, "BAD_manual")
        return {}, {}, {"candidate_anchors": 0, "excluded_before_epoching": 0,
                        "rule_outcomes": {}, "anchor_isi": isi_summary([], evidence["sample_rate"])}
    rows=evidence["streams"].get(decision["source"],[])
    by_sample,details,audit=classify(rows,decision,evidence["sample_rate"])
    bads = [(float(t - raw.first_time), float(d), "BAD_boundary" if str(s).casefold()=="boundary" else str(s)) for t, d, s in
            zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)
            if str(s).lower().startswith(("bad", "edge")) or str(s).casefold()=="boundary"]
    if include_intervals:
        bads.extend((lo, hi - lo, "BAD_manual") for lo, hi in decision.get("bad_intervals_s", []))
    # One physical event per sample. Membership is encoded independently of MNE reader IDs.
    events = [((s - evidence["first_sample"]) / evidence["sample_rate"],
               0., "EH:" + json.dumps(sorted(names), ensure_ascii=False))
              for s, names in sorted(by_sample.items())]
    raw.set_annotations(mne.Annotations(*zip(*(events + bads))) if events or bads else mne.Annotations([], [], []))
    audit["anchor_isi"]=isi_summary([(None,s) for s in sorted(set(by_sample)|set(details))],evidence["sample_rate"])
    return by_sample,details,audit


def retype_channels(raw, types=None):
    current = dict(zip(raw.ch_names, raw.get_channel_types()))
    if types is None:
        types = {name: channel_type(name, header) for name, header in current.items()}
    updates = {name: kind for name, kind in types.items() if kind != current[name]}
    if updates:
        raw.set_channel_types(updates, verbose=False)


def apply(raw, evidence, decision, *, allow_continuous=False):
    original_types = dict(zip(raw.ch_names, raw.get_channel_types()))
    annotate(raw, evidence, decision, include_intervals=True, allow_continuous=allow_continuous)
    raw.drop_channels(decision["drop"])
    raw.rename_channels(decision["rename"])
    retype_channels(raw, {decision["rename"].get(name, name): channel_type(name, header)
                          for name, header in original_types.items() if name not in decision["drop"]})
    evidence["applied_coordinates"] = ensure_eeg_montage(raw.info)
    return raw


def model_summary(evidence):
    # Free-form labels, timestamps, channel names, file paths and sample data stay local.
    return [{code: row for code, row in comparisons.items() if re.fullmatch(r"[0-9]{1,5}", code)}
            for comparisons in evidence["comparisons"].values()]


def build_confirmed_epochs(raw, events, annotation_map, record_id, tmin, tmax, baseline):
    from .overlap_epochs import build_epochs as build_epochs_overlap
    aliases = {f"eh{i}": code for i, code in enumerate(annotation_map.values())}
    labels = {alias: json.loads(desc[3:]) for alias, desc in zip(aliases, annotation_map)}
    ep = build_epochs_overlap(raw, events, aliases, {alias: alias for alias in aliases},
                              record_id, tmin, tmax, baseline=baseline)
    ep.metadata["eh_condition_ids"] = [
        json.dumps(labels[mark], ensure_ascii=False) for mark in ep.metadata["eh_source_description"]]
    return ep
