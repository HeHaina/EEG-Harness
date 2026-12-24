# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Bounded model proposals. Free text, file paths and identifiers never leave this module."""
import json
import re
from . import llm
from ..application.derive import validate_patch
from ..i18n import tr


def tool(name, properties):
    return {"type": "function", "function": {"name": name, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}


PATCH = tool("propose_fork_patch", {
    "n_components": {"type": ["number", "null"], "description": "ICA count or variance fraction, e.g. 95% = 0.95. null if unspecified"},
    "reference_stage": {"type":["string","null"], "enum": ["pre_ica", "post_ica", None], "description": "null if unspecified"},
})
CLARIFY = tool("clarify", {})
VOCAB = re.compile(r"ICA|独立成分|成分|分量|个数|数量|解释率|方差|累积|累计|贡献率|保留|达到|保有|覆盖|取|用|百分之|平均参考|重参考|参考|之前|之后|前置|后置|前|后|设定|设置|设为|设成|设到|调整为|调整|调到|调成|换成|改为|改成|放在|放到|放|先|再|执行|分解|进行|处理|顺序|基于|上次|上一版|那版|这个|这次|其余|其它|其他|参数|不变|照旧|保持|不动|不碰|请|帮我|把|的|为|到|个|和|与|比一下|对比|比较|一下|[0-9]{1,3}(?:\.[0-9]{1,4})?[%％]?|[\s，,。；;：:]", re.I)


def projected_request(text):
    """Closed technical vocabulary, full coverage required: never drop an unknown clause."""
    if len(text) > 200 or not re.search(r"ICA|成分|分量|参考|方差", text, re.I):
        return None
    tokens = VOCAB.findall(text)
    if "".join(tokens) != text or re.search(r"\d{4}|\d\.\d{5}", text):
        return None
    return " ".join(t.strip() for t in tokens if t.strip())


def normalize(args):
    if not isinstance(args, dict) or set(args) != {"n_components", "reference_stage"}:
        raise ValueError(tr("模型字段与工具定义不符，未生成草案"))
    n, stage = args["n_components"], args["reference_stage"]
    if isinstance(n, str) and re.fullmatch(r"\d+(?:\.\d+)?[%％](?: variance)?", n):
        n = float(re.split("[%％]", n)[0]) / 100
    patch = {}
    if n is not None:
        patch["ica"] = {"n_components": n}
    if stage is not None:
        patch["reference_stage"] = {"before_ica":"pre_ica","after_ica":"post_ica"}.get(stage, stage)
    validate_patch(patch)
    return patch


def proposal(context, text):
    request = projected_request(text)
    if not request:
        raise ValueError(tr("含未识别的参数或私有文本，请仅说明要改的 ICA 成分数或参考时机。"))
    response = llm.chat([
        {"role":"system","content":"从请求提取明确的改动。省略的槽位填 null；有歧义选 clarify。只提议，不执行。"},
        {"role":"user","content":json.dumps({"request":request},ensure_ascii=False)}
    ], tools=[PATCH, CLARIFY], tool_choice="auto", max_tokens=1536)
    calls = response.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "propose_fork_patch":
        raise ValueError(tr("请明确一个成分数或参考时机，未创建执行。"))
    args = json.loads(calls[0]["function"]["arguments"])
    patch = normalize(args)
    nums = re.findall(r"(百分之)?(\d+(?:\.\d+)?)\s*([%％]?)", text)
    if len(nums) != int("ica" in patch) or any(
        float(x)/(100 if pre or pct else 1) != patch["ica"]["n_components"] for pre,x,pct in nums
    ):
        raise ValueError(tr("模型提议的数值与请求不一致，未生成草案"))
    if ("参考" in text) != ("reference_stage" in patch):
        raise ValueError(tr("模型提议的参考设置与请求不一致"))
    if "reference_stage" in patch:
        stages = {s for word,s in (("前","pre_ica"),("后","post_ica")) if word in text}
        if stages and stages != {patch["reference_stage"]}:
            raise ValueError(tr("模型提议的参考顺序与请求不一致"))
    return patch
