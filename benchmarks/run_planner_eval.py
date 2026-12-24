# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Only authored, non-patient commands are sent in model mode."""

import argparse, json, sys, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_harness.agent import llm
from eeg_harness.agent.harness_loop import classify, patch_for
from eeg_harness.agent.planner import parse_request


def run(mode, language="all", base_url=None, model=None, api_key=None, reasoning_effort=None):
    rows = json.loads(Path(__file__).with_name("planner_eval.json").read_bytes())
    rows = [row for row in rows if language == "all" or row.get("lang", "zh") == language]
    cfg = None
    if mode != "rules":
        cfg = llm.load_config()
        if base_url or model:
            cfg = llm.LLMConfig(base_url=base_url or (cfg.base_url if cfg else ""),
                                model=model or (cfg.model if cfg else ""),
                                api_key=api_key if api_key is not None else (cfg.api_key if cfg else ""))
        if not cfg or not cfg.base_url or not cfg.model:
            raise ValueError("Configure the model endpoint and model name")
        if reasoning_effort is not None:
            cfg = replace(cfg, extra={**cfg.extra, "reasoning_effort": reasoning_effort})

    def one(row):
        prompt = row["prompt"]
        expected = {k: v for k, v in row.items() if k not in ("prompt", "id", "lang")}
        try:
            if mode == "rules":
                action = classify(prompt) or "draft_plan"
                pred = {"action": action}
                if action == "draft_plan":
                    pred["template"] = parse_request(prompt).profile_id
                if action == "propose_fork_patch":
                    pred["patch"] = patch_for(prompt)
            else:
                from eeg_harness.agent.model_proposal import PATCH, CLARIFY, normalize, tool
                tools = [PATCH, CLARIFY, tool("draft_plan", {"template": {"type": "string", "enum": ["p300_default", "erp_default"]}}),
                         *[tool(name,{}) for name in ("compare_runs","diagnose_job","search_eeh_docs")]]
                response = llm.chat([{"role":"system","content":"Make exactly one tool call. Use draft_plan for a new P300 task, diagnose_job for run troubleshooting, search_eeh_docs for software questions, compare_runs for two versions, propose_fork_patch for parameter changes, and clarify for an underspecified difference-wave significance request."},
                                     {"role":"user","content":prompt}], cfg=cfg, tools=tools, tool_choice="auto")
                calls = response.get("tool_calls") or []
                if len(calls) != 1:
                    return dict(id=row["id"], expected=expected, error="no_tool_call" if not calls else "multiple_tool_calls", ok=False)
                call = calls[0]["function"]
                args = json.loads(call["arguments"])
                pred = {"action": call["name"]}
                if call["name"] == "propose_fork_patch":
                    pred["patch"] = normalize(args)
                else:
                    pred.update(args)
            return dict(
                id=row["id"], expected=expected, prediction=pred, ok=pred == expected
            )
        except Exception as exc:
            return dict(
                id=row["id"], expected=expected, error=type(exc).__name__, ok=False
            )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(one, rows))
    summaries = {}
    for act in sorted({r["action"] for r in rows}):
        vals = [r for r in results if r["expected"]["action"] == act]
        summaries[act] = [sum(r["ok"] for r in vals), len(vals)]
    return dict(
        mode=mode, model=cfg.model if cfg else None, summary=summaries, results=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["rules", "ollama", "api"])
    parser.add_argument("--backend", choices=["rules", "ollama", "api"])
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--lang", choices=["all", "both", "zh", "en"], default="all")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument("--reasoning-effort")
    a = parser.parse_args()
    mode = a.backend or a.mode
    if not mode:
        parser.error("provide a backend with --backend or the positional mode")
    if a.backend and a.mode and a.backend != a.mode:
        parser.error("backend conflicts with positional mode")
    result = run(mode, "all" if a.lang == "both" else a.lang, a.base_url, a.model, a.api_key, a.reasoning_effort)
    if a.output:
        a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(result["summary"])
    raise SystemExit(0 if all(item["ok"] for item in result["results"]) else 1)
