# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from .bundle import ReportBundle
from .profile import ReportProfile
from ..core.study import trace_key
from ..core.objects import new_id


class SingleRecordBundle(ReportBundle):
    """One acquisition, its selected evidence and accountable signatory."""


class StudyBundle(ReportBundle):
    @classmethod
    def from_study(cls, store, sid):
        study = store.load(sid)
        members = study["payload"]["members"]
        methods = []
        results = []
        parents = [study["id"]]
        for kind in ("MS", "MT", "DC", "RT"):
            for obj in store.list(sid, kind):
                p = obj["payload"]
                parents.append(obj["id"])
                if kind == "MS":
                    methods.append(f"{p.get('kind','测量')}：{p.get('parameters',{})}")
                if kind == "RT":
                    base = {"结果对象": obj["id"], "模型": p.get("model", "")}
                    for row in p.get("rows", []):
                        results.append(
                            {
                                **base,
                                **{
                                    k: v
                                    for k, v in row.items()
                                    if k
                                    in {
                                        "term",
                                        "condition",
                                        "channel",
                                        "roi",
                                        "estimate",
                                        "ci95",
                                        "se",
                                        "statistic",
                                        "p",
                                        "p_adjusted",
                                        "unit",
                                    }
                                },
                            }
                        )
                    if p.get("model") == "cluster_permutation":
                        results.extend(
                            {**base, "簇": i + 1, "簇校正 p": c["p_cluster"]}
                            for i, c in enumerate(p.get("clusters", []))
                        )
                    if not any(r["结果对象"] == obj["id"] for r in results):
                        results.append(base)
        n = len({m["subject_id"] for m in members})
        profile = ReportProfile.from_dict(
            {"profile_id": "group_study", "institution": {"title": "群体研究分析草稿"}}
        )
        bundle = cls(
            new_id("REPORT"),
            sid,
            profile.to_dict(),
            identity={"研究": sid},
            test={
                "方法": f"按冻结的研究快照纳入 {n} 名被试、{len(members)} 条分段记录。"
                + "；".join(methods)
            },
            statistics=results,
            trace={"objects": parents, "study_hash": study["sha256"],
                   "trace_sources": [trace_key(member) for member in members]},
        )
        bundle.freeze()
        return bundle
