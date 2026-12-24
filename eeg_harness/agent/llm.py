# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""OpenAI 兼容的模型客户端（支持本地部署）。

配置优先级：
  1. 环境变量  EEG_LLM_BASE_URL / EEG_LLM_API_KEY / EEG_LLM_MODEL
  2. 用户配置  %USERPROFILE%\\.eeg-harness\\llm.json
  3. 工程配置  <repo>\\llm.json

本地模型（ollama / vLLM / LM Studio）也走同一接口，把 base_url 指过去即可，
api_key 可以留空或填任意占位串。

安全约定：本模块任何错误信息、日志、返回结构里都不出现 api_key 原文。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..i18n import tr

CONFIG_ENV = {
    "base_url": "EEG_LLM_BASE_URL",
    "api_key": "EEG_LLM_API_KEY",
    "model": "EEG_LLM_MODEL",
}


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class LLMConfig:
    base_url: str
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    timeout: int = 60
    extra: dict[str, Any] = field(default_factory=dict)

    def redacted(self) -> dict:
        key = self.api_key or ""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "api_key": (key[:4] + "…" + key[-4:]) if len(key) > 10 else (tr("已设置") if key else tr("未设置")),
            "temperature": self.temperature,
            "timeout": self.timeout,
        }

    @property
    def chat_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if not base.endswith("/v1"):
            base = base + "/v1"
        return base + "/chat/completions"


def _candidate_config_files() -> list[Path]:
    here = Path(__file__).resolve().parents[2]
    files = [Path.home() / ".eeg-harness-public" / "llm.json", here / "llm.json"]
    return files


def load_config() -> LLMConfig | None:
    """读取配置；缺失返回 None（调用方应显示"规则模式"）。"""
    data: dict[str, Any] = {}
    for f in _candidate_config_files():
        if f.exists():
            try:
                data = json.loads(f.read_text(encoding="utf-8-sig"))
                break
            except (OSError, json.JSONDecodeError):
                continue
    base = os.environ.get(CONFIG_ENV["base_url"]) or data.get("base_url") or ""
    key = os.environ.get(CONFIG_ENV["api_key"]) or data.get("api_key") or ""
    model = os.environ.get(CONFIG_ENV["model"]) or data.get("model") or ""
    if not base or not model:
        return None
    return LLMConfig(
        base_url=base,
        api_key=key,
        model=model,
        temperature=float(data.get("temperature", 0.2)),
        timeout=int(data.get("timeout", 60)),
        extra=({"reasoning_effort": effort}
               if (effort := os.getenv("EEG_LLM_REASONING_EFFORT")) else {}),
    )


def is_configured() -> bool:
    return load_config() is not None


def _headers(cfg: LLMConfig) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if cfg.api_key:
        h["Authorization"] = f"Bearer {cfg.api_key}"
    return h


from asyncio import CancelledError
from contextvars import ContextVar

# Each desktop turn owns its own cancellation probe, including nested planner calls.
turn_interrupted = ContextVar("turn_interrupted", default=None)


def check_interruption():
    probe = turn_interrupted.get()
    if probe and probe():
        raise CancelledError()


def chat(messages: list[dict], tools: list[dict] | None = None,
         tool_choice: Any = None, cfg: LLMConfig | None = None,
         force_json: bool = False, max_tokens: int | None = None) -> dict:
    """一次 chat/completions 调用，返回 message 字典。

    返回结构：{"role", "content", "tool_calls", "usage", "model"}
    """
    check_interruption()
    cfg = cfg or load_config()
    if cfg is None:
        raise LLMError(tr(
            "未配置模型：设置环境变量 EEG_LLM_BASE_URL / EEG_LLM_API_KEY / EEG_LLM_MODEL，"
            "或写 %USERPROFILE%\\.eeg-harness\\llm.json"
        ))

    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
    }
    if "reasoning_effort" in cfg.extra:
        payload["reasoning_effort"] = cfg.extra["reasoning_effort"]
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if force_json:
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        cfg.chat_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(cfg),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise LLMError(tr("模型服务返回 HTTP {code}", code=exc.code), status=exc.code) from None
    except urllib.error.URLError as exc:
        raise LLMError(tr("连不上模型服务：{reason}", reason=type(exc.reason).__name__ if getattr(exc, "reason", None) else "URLError")) from None
    except json.JSONDecodeError:
        raise LLMError(tr("模型返回的不是有效 JSON")) from None

    finally:
        check_interruption()

    try:
        choice = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise LLMError(tr("模型响应结构不符合 OpenAI 兼容格式")) from None

    return {
        "role": choice.get("role", "assistant"),
        "content": choice.get("content") or "",
        **({"reasoning_content": choice["reasoning_content"]} if choice.get("reasoning_content") else {}),
        "tool_calls": choice.get("tool_calls") or [],
        "usage": body.get("usage") or {},
        "model": body.get("model") or cfg.model,
    }


def ping(cfg: LLMConfig | None = None) -> dict:
    """最小连通性检查（不消耗工具调用）。"""
    cfg = cfg or load_config()
    if cfg is None:
        return {"ok": False, "reason": tr("未配置")}
    try:
        msg = chat([{"role": "user", "content": "只回复 ok"}], cfg=cfg)
        return {"ok": True, "model": msg["model"], "preview": (msg["content"] or "")[:40]}
    except LLMError as exc:
        return {"ok": False, "reason": str(exc)}
