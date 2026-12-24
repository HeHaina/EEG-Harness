# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Public control vocabulary; intentionally independent of the plugin registry."""

STR = {"type": "string"}


def obj(props=None, required=()):
    return {
        "type": "object",
        "properties": props or {},
        "required": list(required),
        "additionalProperties": False,
    }


REF = obj(
    {
        k: {"type": ["string", "null"]}
        for k in (
            "job_id",
            "epochs_id",
            "epochs_hash",
            "mapping_hash",
            "mapping_review",
            "overlay_hash",
            "epoch_review",
        )
    },
    (
        "job_id",
        "epochs_id",
        "epochs_hash",
        "mapping_hash",
        "mapping_review",
        "overlay_hash",
        "epoch_review",
    ),
)
PARAM = obj(
    {
        "conditions": {"type": "array", "items": STR},
        "channel": STR,
        "window_ms": {"type": "array", "items": {"type": "number"}},
    }
)
TOOLS = {
    "inspect_context": ("投影已绑定任务或研究的脱敏上下文", obj()),
    "available_actions": (
        "核对操作、缺项、复核和版本",
        obj(
            {
                "params": PARAM,
                "expected_refs": {
                    "oneOf": [
                        REF,
                        obj(
                            {"study_id": STR, "study_hash": STR},
                            ("study_id", "study_hash"),
                        ),
                    ]
                },
            }
        ),
    ),
    "submit_action": (
        "提交有版本锁的描述性差异波",
        obj(
            {
                "action": {"type": "string", "enum": ["erp_difference"]},
                "params": PARAM,
                "expected_refs": REF,
                "idempotency_key": STR,
            },
            ("action", "params", "expected_refs", "idempotency_key"),
        ),
    ),
    "get_task_status": ("查询同一任务内的命令", obj({"task_id": STR}, ("task_id",))),
    "get_result_summary": (
        "获取经校验的脱敏数值摘要",
        obj({"task_id": STR}, ("task_id",)),
    ),
    "read_skill": ("读取已发布的方法或课题规则", obj({"id": STR}, ("id",))),
}
