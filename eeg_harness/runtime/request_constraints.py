"""Deterministic request-constraint extraction, cross-turn merging, and coverage comparison.

Constraints are derived only from the (redacted) user request text plus the
bound session context.  They are never written by the model and never stored
as part of a deliverable or review decision.  The functions here are pure:
they read text/state and return plain data.

Schema v2 keeps a structured, cross-turn ledger with:
  - ``constraints``: active entries carrying scope, source_turn_id, inherited flag
  - ``history``: superseded and revoked entries for auditability
  - ``unresolved``: malformed or ambiguous fragments (e.g. reversed windows)
"""
from __future__ import annotations

from copy import deepcopy
import re

VERSION = 2

_RANGE = re.compile(
    r"(?<![A-Za-z0-9.])([-\u2212]?\d+(?:\.\d+)?)\s*[-\u2011\u2013\u2014~～到至]\s*([-\u2212]?\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)",
    re.I,
)
_WINDOW_NAME = re.compile(r"([A-Za-z][A-Za-z0-9_]{1,20})\s*窗")
_STATS = re.compile(r"统计|统计表|统计导|统计通道")
_DISPLAY = re.compile(r"图|显示|绘制|画")
_FORBID_SCRIPT = re.compile(
    r"(?:先|暂|暂时)?(?:别|不要|不用|禁止|不做|暂缓|稍后)\s*(?:导|导出|生成|出)?\s*(?:出)?(?:脚本|mne\s*脚本|复现脚本)",
    re.I,
)
_FORBID_ANY_SCRIPT = re.compile(r"(?:先|暂)?(?:别|不要|不用|禁止|暂缓)[^，,。；;]{0,8}脚本", re.I)
_REVOKE_SCRIPT = re.compile(
    r"(?:现在|可以|允许|恢复|补导|补出|要导|需要导|导出|生成|取消[^，,。；;]{0,4}(?:限制|禁止))[^，,。；;]{0,8}脚本",
    re.I,
)
_PRESERVE = re.compile(r"照旧|不变|保持|沿用|维持|原样|另一个不变|其余不变|其他不变|另一项照旧")
_REF_STRIP = re.compile(
    r"以\s*[A-Za-z][A-Za-z0-9_]{1,7}\s*为参考|参考(?:通道|导联|电极)?(?:为|用|取)?\s*[A-Za-z][A-Za-z0-9_]{1,7}",
    re.I,
)
_SWAP_OLD_STRIP = re.compile(
    r"(?:把|将|从)\s*[A-Za-z][A-Za-z0-9_]{1,7}\s*(?:换成|改成|替换为|改为|换为|变更为)",
    re.I,
)
_NEGATED_CHANNEL_ACTION = re.compile(
    r"(?:不|别|不要|禁止|排除|剔除)(?:再)?(?:画|绘制|显示|看|统计)",
)
_CHOICE_PHRASE = re.compile(r"任选|二选一|三选一|选一个|或(?:者)?[^，,。；;]{0,6}(?:任选|之一|一个)")
_CHANNEL_OR_PAIR = re.compile(r"[A-Za-z][A-Za-z0-9_]{1,7}\s*或(?:者)?\s*[A-Za-z][A-Za-z0-9_]{1,7}")
_READONLY_CLAUSE = re.compile(r"不修改|别改|不要改|只比较|仅比较|只核对|仅核对|先核对|先比较")
_CONTINUE_ONLY = re.compile(r"^(?:继续|接着|continue|resume)[。！!.\s]*$", re.I)


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", str(value).casefold())


def _flex_task_pattern(task: str) -> re.Pattern[str] | None:
    """Build a separator-tolerant pattern from a real bound task id."""
    parts = [p for p in re.split(r"[-_/\s]+", str(task).strip()) if p]
    if not parts:
        return None
    # Split alpha/digit transitions too so "1back" matches "1-back" and "gonogo" matches "go/nogo"
    expanded: list[str] = []
    for part in parts:
        sub = re.findall(r"[A-Za-z]+|\d+|[\u4e00-\u9fff]+", part)
        expanded.extend(sub if sub else [part])
    joined = r"[-\u2011\u2013/_\s]*".join(re.escape(tok) for tok in expanded)
    # Also allow "go-nogo" / "go/nogo" to match "gonogo"
    if len(expanded) == 1 and re.fullmatch(r"gonogo", expanded[0], re.I):
        joined = r"go[-\u2011\u2013/_\s]*no[-\u2011\u2013/_\s]*go"
    return re.compile(rf"(?<![A-Za-z0-9])({joined})(?![A-Za-z0-9])", re.I)


def _tasks_in(clause: str, known_tasks: list[str]) -> list[str]:
    """Match bound task names dynamically without hardcoded task regexes."""
    if not known_tasks or not clause:
        return []
    hits: list[tuple[int, str]] = []
    seen: set[str] = set()
    # Longer task names take precedence to avoid prefix shadowing.
    for task in sorted(known_tasks, key=lambda t: len(_norm(t)), reverse=True):
        pat = _flex_task_pattern(task)
        if not pat:
            continue
        m = pat.search(clause)
        if m and task not in seen:
            seen.add(task)
            hits.append((m.start(), task))
    hits.sort(key=lambda item: item[0])
    return [task for _, task in hits]


def _channels_in(clause: str, known: dict[str, str]) -> list[str]:
    """Whole-token channel matching; ``C3`` must not match ``C33``."""
    found, seen = [], set()
    if not known:
        return found
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_]{1,7}", clause):
        canonical = known.get(token.casefold())
        if canonical and canonical.casefold() not in seen:
            seen.add(canonical.casefold())
            found.append(canonical)
    return found


def _resolve_channel_spelling(name: str, known: dict[str, str]) -> str | None:
    return known.get(name.casefold())


def _clauses(text: str):
    """Keep display context across commas, never across sentence boundaries."""
    for sentence in re.split(r"[。；;！!\n]+", text or ""):
        display = False
        for piece in re.split(r"[，,]+", sentence):
            piece = piece.strip()
            if not piece:
                continue
            if re.search(r"统计|测量|指标|成分|[A-Za-z]+\d+\s*(?:时间)?窗", piece):
                display = False
            elif _DISPLAY.search(piece):
                display = True
            yield piece, display


def _to_float(raw: str) -> float:
    return float(str(raw).replace("\u2212", "-"))


def _is_continue_request(text: str) -> bool:
    return bool(_CONTINUE_ONLY.match((text or "").strip()))


def _make_item(
    field: str,
    op: str,
    evidence: str,
    *,
    turn_id: str | None = None,
    idx: int = 0,
    tasks: list[str] | None = None,
    slots: list[str] | None = None,
    name: str | None = None,
    value=None,
) -> dict:
    task_list = list(tasks or [])
    slot_list = list(slots or [])
    if slot_list:
        scope = {"kind": "slot", "tasks": task_list, "slots": slot_list}
    elif task_list:
        scope = {"kind": "task", "tasks": task_list, "slots": []}
    else:
        scope = {"kind": "cohort", "tasks": [], "slots": []}
    cid_prefix = turn_id or "T"
    item = {
        "id": f"{cid_prefix}:{idx}:{field}",
        "field": field,
        "op": op,
        "scope": scope,
        "source": "user_declared",
        "source_turn_id": turn_id,
        "updated_turn_id": turn_id,
        "inherited": False,
        "status": "active",
        "supersedes": None,
        "evidence": evidence,
    }
    if task_list:
        item["tasks"] = task_list
    if slot_list:
        item["slots"] = slot_list
    if name is not None:
        item["name"] = name
    if value is not None:
        item["value"] = value
    return item


def _strip_channel_noise(clause: str) -> str:
    cleaned = _REF_STRIP.sub(" ", clause or "")
    cleaned = _SWAP_OLD_STRIP.sub(" ", cleaned)
    return cleaned


def extract_constraints(request: str, context: dict | None = None, *, turn_id: str | None = None) -> dict:
    """Extract request constraints from a user utterance.

    Only explicit, enumerable requirements are extracted.  Unknown or malformed
    forms are placed in ``unresolved`` (never guessed).  ``context`` may carry
    ``tasks`` (bound task ids), ``channels`` (measured canonical channel names),
    and ``slots`` (optional slot descriptors).
    """
    context = context or {}
    known_channels: dict[str, str] = {}
    for name in context.get("channels") or []:
        if isinstance(name, str) and name.strip():
            known_channels.setdefault(name.strip().casefold(), name.strip())
    tasks = [t for t in (context.get("tasks") or []) if isinstance(t, str) and t.strip()]
    slot_rows = [s for s in (context.get("slots") or []) if isinstance(s, dict)]
    text = request or ""
    constraints: list[dict] = []
    unresolved: list[dict] = []
    window_tasks: list[str] = []
    idx = 0

    def add(field, op, evidence, **kw):
        nonlocal idx
        idx += 1
        constraints.append(_make_item(field, op, evidence, turn_id=turn_id, idx=idx, **kw))

    for clause, display_window in _clauses(text):
        if _READONLY_CLAUSE.search(clause):
            continue
        clause_tasks = _tasks_in(clause, tasks)
        # Resolve explicit slot handles/subjects if present in clause
        clause_slots: list[str] = []
        for row in slot_rows:
            slot_id = row.get("slot")
            subj = row.get("subject")
            if slot_id and re.search(rf"(?<![A-Za-z0-9_]){re.escape(str(slot_id))}(?![A-Za-z0-9_])", clause):
                if slot_id not in clause_slots:
                    clause_slots.append(str(slot_id))
            elif subj and re.search(rf"(?<![A-Za-z0-9_]){re.escape(str(subj))}(?![A-Za-z0-9_])", clause, re.I):
                if slot_id and slot_id not in clause_slots:
                    clause_slots.append(str(slot_id))

        cleaned_for_channels = _strip_channel_noise(clause)
        channels = _channels_in(cleaned_for_channels, known_channels)

        # ---- metric / statistics windows ----
        rng = _RANGE.search(clause)
        has_window_word = bool(re.search(r"窗", clause))
        if rng and has_window_word and not display_window and re.search(r"改|换|设|调|变", clause):
            lo, hi, unit = _to_float(rng.group(1)), _to_float(rng.group(2)), rng.group(3).lower()
            if unit in {"ms", "毫秒"}:
                lo, hi = lo / 1000.0, hi / 1000.0
            if lo >= hi:
                unresolved.append({"reason": "invalid_window_range", "evidence": clause, "value": [lo, hi]})
                continue
            name_match = _WINDOW_NAME.search(clause)
            name = name_match.group(1) if name_match else None
            target_tasks = list(clause_tasks)
            if not target_tasks and re.search(r"(?:两|2)?个?任务|两项|两任务", clause):
                target_tasks = list(tasks)
            if not target_tasks and tasks:
                target_tasks = list(tasks)
            for t in target_tasks:
                if t not in window_tasks:
                    window_tasks.append(t)
            if name:
                add("metrics.window_s", "replace_one", clause, tasks=target_tasks, slots=clause_slots,
                    name=name, value=[lo, hi])
            else:
                add("metrics.window_s", "replace_all", clause, tasks=target_tasks, slots=clause_slots,
                    value=[lo, hi])
            continue

        # ---- preserve other windows ("another one unchanged") ----
        if _PRESERVE.search(clause) and (not channels or window_tasks):
            anchor = window_tasks or clause_tasks
            if anchor:
                others = [t for t in (tasks or anchor) if _norm(t) not in {_norm(x) for x in anchor}]
                if others:
                    add("metrics.windows", "preserve", clause, tasks=others)
                    continue

        # ---- negated channel action or choice phrase ----
        is_negated = bool(_NEGATED_CHANNEL_ACTION.search(clause))
        is_choice = bool(_CHOICE_PHRASE.search(clause) or _CHANNEL_OR_PAIR.search(clause))

        # ---- statistics channels ----
        if channels and _STATS.search(clause):
            if is_negated or is_choice:
                continue
            scope_tasks = list(clause_tasks)
            if not scope_tasks and tasks:
                scope_tasks = list(tasks)
            op = "exact_set" if re.search(r"(?:只|仅)", clause) else "contains_all"
            add("stats.channels", op, clause, tasks=scope_tasks, slots=clause_slots, value=channels)
            continue

        # ---- display channels ----
        if channels and _DISPLAY.search(clause) and not _STATS.search(clause):
            if is_negated or is_choice:
                continue
            add("display.channels", "ordered", clause, value=channels)
            continue

        # ---- script prohibition / revocation ----
        if _FORBID_ANY_SCRIPT.search(clause) or _FORBID_SCRIPT.search(clause):
            add("delivery.mne_script", "forbid_create", clause)
            continue
        if _REVOKE_SCRIPT.search(clause):
            add("delivery.mne_script", "revoke", clause)
            continue

    return {"version": VERSION, "turn_id": turn_id, "constraints": constraints, "history": [], "unresolved": unresolved}


def extract_for_turn(request: str, *, tasks=None, channels=None, slots=None, turn_id: str | None = None) -> dict:
    return extract_constraints(
        request,
        {"tasks": list(tasks or []), "channels": list(channels or []), "slots": list(slots or [])},
        turn_id=turn_id,
    )


# ---------------------------------------------------------------------------
# Cross-turn constraint merging
# ---------------------------------------------------------------------------

def _archive(entry: dict, status: str, turn_id: str | None) -> dict:
    archived = deepcopy(entry)
    archived["status"] = status
    archived["updated_turn_id"] = turn_id
    if status == "superseded":
        archived["superseded_by"] = turn_id
    elif status == "revoked":
        archived["revoked_by"] = turn_id
    return archived


def _entry_tasks(entry: dict) -> list[str]:
    return [str(t) for t in (entry.get("tasks") or (entry.get("scope") or {}).get("tasks") or [])]


def _entry_slots(entry: dict) -> list[str]:
    return [str(s) for s in (entry.get("slots") or (entry.get("scope") or {}).get("slots") or [])]


def _narrow_entry(entry: dict, remaining_tasks: list[str], turn_id: str | None) -> dict:
    narrowed = deepcopy(entry)
    narrowed["tasks"] = list(remaining_tasks)
    scope = dict(narrowed.get("scope") or {})
    scope["kind"] = "task"
    scope["tasks"] = list(remaining_tasks)
    narrowed["scope"] = scope
    narrowed["updated_turn_id"] = turn_id
    return narrowed


def merge_constraints(
    prior: dict | None,
    incoming: dict | None,
    *,
    turn_id: str | None = None,
    mount_id: str | None = None,
    is_continue: bool = False,
    is_readonly: bool = False,
) -> dict:
    """Merge current-turn extracted constraints into the persistent session ledger.

    - Resets when ``mount_id`` changes from ``prior``.
    - Marks carried-forward active entries with ``inherited=True``.
    - Supports explicit override (archives prior entry as ``superseded``) and
      explicit revocation (archives prior entry as ``revoked``).
    - Preserves all active constraints on ``继续`` or read-only turns.
    """
    prior = prior if isinstance(prior, dict) else {}
    incoming = incoming if isinstance(incoming, dict) else {}
    prior_mount = prior.get("mount_id")
    reset = bool(mount_id and prior_mount and str(mount_id) != str(prior_mount))

    active: list[dict] = []
    history: list[dict] = []
    if not reset:
        for item in prior.get("constraints") or []:
            if not isinstance(item, dict) or item.get("status", "active") != "active":
                continue
            carried = deepcopy(item)
            carried["inherited"] = True
            carried.setdefault("status", "active")
            active.append(carried)
        history = deepcopy(list(prior.get("history") or []))

    new_items = [deepcopy(item) for item in (incoming.get("constraints") or []) if isinstance(item, dict)]
    unresolved = list(incoming.get("unresolved") or [])

    if is_continue or (is_readonly and not new_items):
        return {
            "version": VERSION,
            "mount_id": mount_id or prior_mount,
            "turn_id": turn_id or prior.get("turn_id"),
            "constraints": active,
            "history": history,
            "unresolved": unresolved,
        }

    for item in new_items:
        field = item.get("field")
        op = item.get("op")
        in_tasks = _entry_tasks(item)
        in_slots = _entry_slots(item)
        in_name = item.get("name")
        item["source_turn_id"] = item.get("source_turn_id") or turn_id
        item["updated_turn_id"] = turn_id
        item["inherited"] = False
        item["status"] = "active"

        if op == "revoke":
            kept: list[dict] = []
            for existing in active:
                if existing.get("field") == field and (
                    (field == "delivery.mne_script" and existing.get("op") == "forbid_create")
                    or (in_tasks and set(_entry_tasks(existing)) & set(in_tasks))
                    or (not in_tasks and existing.get("field") == field)
                ):
                    history.append(_archive(existing, "revoked", turn_id))
                else:
                    kept.append(existing)
            active = kept
            continue

        kept = []
        superseded_from: str | None = None
        for existing in active:
            ex_field = existing.get("field")
            ex_op = existing.get("op")
            ex_tasks = _entry_tasks(existing)
            ex_slots = _entry_slots(existing)
            ex_name = existing.get("name")
            same_slot_scope = set(ex_slots) == set(in_slots)

            if field in {"display.channels", "delivery.mne_script"} and ex_field == field:
                history.append(_archive(existing, "superseded", turn_id))
                superseded_from = superseded_from or existing.get("source_turn_id")
                continue

            if field == "stats.channels" and ex_field == "stats.channels" and same_slot_scope:
                overlap = set(ex_tasks) & set(in_tasks) if (ex_tasks and in_tasks) else (not ex_tasks and not in_tasks)
                if overlap:
                    history.append(_archive(existing, "superseded", turn_id))
                    superseded_from = superseded_from or existing.get("source_turn_id")
                    if ex_tasks and in_tasks:
                        rem = [t for t in ex_tasks if t not in set(in_tasks)]
                        if rem:
                            kept.append(_narrow_entry(existing, rem, turn_id))
                    continue

            if field == "metrics.window_s" and same_slot_scope:
                same_name = (not in_name or not ex_name or str(ex_name).casefold() == str(in_name).casefold())
                overlap_tasks = set(ex_tasks) & set(in_tasks) if (ex_tasks and in_tasks) else (ex_tasks == in_tasks)
                if ex_field == "metrics.window_s" and overlap_tasks and same_name:
                    history.append(_archive(existing, "superseded", turn_id))
                    superseded_from = superseded_from or existing.get("source_turn_id")
                    if ex_tasks and in_tasks:
                        rem = [t for t in ex_tasks if t not in set(in_tasks)]
                        if rem:
                            kept.append(_narrow_entry(existing, rem, turn_id))
                    continue
                if ex_field == "metrics.windows" and ex_op == "preserve" and overlap_tasks:
                    history.append(_archive(existing, "superseded", turn_id))
                    superseded_from = superseded_from or existing.get("source_turn_id")
                    if ex_tasks and in_tasks:
                        rem = [t for t in ex_tasks if t not in set(in_tasks)]
                        if rem:
                            kept.append(_narrow_entry(existing, rem, turn_id))
                    continue

            if field == "metrics.windows" and op == "preserve" and ex_field == "metrics.windows" and ex_op == "preserve":
                overlap_tasks = set(ex_tasks) & set(in_tasks) if (ex_tasks and in_tasks) else (ex_tasks == in_tasks)
                if overlap_tasks:
                    history.append(_archive(existing, "superseded", turn_id))
                    superseded_from = superseded_from or existing.get("source_turn_id")
                    if ex_tasks and in_tasks:
                        rem = [t for t in ex_tasks if t not in set(in_tasks)]
                        if rem:
                            kept.append(_narrow_entry(existing, rem, turn_id))
                    continue

            kept.append(existing)

        if superseded_from is not None:
            item["supersedes"] = superseded_from
        kept.append(item)
        active = kept

    return {
        "version": VERSION,
        "mount_id": mount_id or prior_mount,
        "turn_id": turn_id or prior.get("turn_id"),
        "constraints": active,
        "history": history,
        "unresolved": unresolved,
    }


# ---------------------------------------------------------------------------
# Coverage comparison
# ---------------------------------------------------------------------------

def _casefold_set(values) -> set[str]:
    return {str(v).casefold() for v in (values or [])}


def _window_matches(actual, want) -> bool:
    if not isinstance(actual, (list, tuple)) or len(actual) != 2:
        return False
    try:
        a, b = float(actual[0]), float(actual[1])
        c, d = float(want[0]), float(want[1])
    except (TypeError, ValueError):
        return False
    return abs(a - c) <= 1e-9 and abs(b - d) <= 1e-9


def _check_channel_list(field: str, op: str, want: list[str], actual, *, task: str | None = None, slot: str | None = None) -> dict | None:
    if actual is None:
        issue = {"field": field, "missing": want, "actual": []}
    else:
        actual_list = [str(x) for x in actual]
        missing = [w for w in want if str(w).casefold() not in _casefold_set(actual_list)]
        extra = [] if op == "contains_all" else [a for a in actual_list if a.casefold() not in {str(w).casefold() for w in want}]
        if not missing and not (op == "exact_set" and (extra or len(actual_list) != len(want))):
            return None
        issue = {"field": field, "missing": missing, "actual": actual_list}
        if extra:
            issue["extra"] = extra
    if task is not None:
        issue["task"] = task
    if slot is not None:
        issue["slot"] = slot
    return issue


def _check_window_map(
    op: str,
    names: list[str] | None,
    want,
    actual,
    prior,
    *,
    task: str | None = None,
    slot: str | None = None,
) -> list[dict]:
    found: list[dict] = []

    def emit(field_name, missing, actual_val):
        issue = {"field": field_name, "missing": missing, "actual": actual_val}
        if task is not None:
            issue["task"] = task
        if slot is not None:
            issue["slot"] = slot
        found.append(issue)

    if actual is None:
        emit("metrics.window_s", names or ["window"], None)
        return found
    if names:
        name = names[0]
        if name not in actual:
            matches = [k for k in actual if k.casefold() == name.casefold()]
            if not matches:
                emit("metrics.window_s", [name], sorted(actual))
                name = None
            else:
                name = matches[0]
        if name is not None and not _window_matches(actual[name], want):
            emit("metrics.window_s", [name], actual[name])
    else:
        if op == "replace_one":
            if not any(_window_matches(v, want) for v in actual.values()):
                emit("metrics.window_s", ["window"], actual)
        elif op == "replace_all":
            bad = {k: v for k, v in actual.items() if not _window_matches(v, want)}
            if bad:
                emit("metrics.window_s", [str(want)], actual)
    if prior and names:
        touched = [
            k for k, v in prior.items()
            if k.casefold() != names[0].casefold()
            and (k not in actual or not _window_matches(actual[k], v))
        ]
        if touched:
            emit("metrics.windows", ["unchanged:" + ",".join(sorted(touched))], sorted(actual))
    return found


def compare_constraints(constraints: dict, projection: dict, phase: str = "proposal") -> list[dict]:
    """Return structured gaps for active constraints not covered by ``projection``.

    Supports both task-level projections (v1) and per-slot projections (v2:
    ``slot_tasks``, ``slot_stats_channels``, ``slot_metric_windows``,
    ``slot_prior_windows``) so a single deviant subject is never masked by the
    first slot in a task.
    """
    issues: list[dict] = []
    items = constraints.get("constraints") if isinstance(constraints, dict) else None
    if not items:
        return issues
    task_order = [str(t) for t in (projection.get("tasks") or [])]
    stats = projection.get("stats_channels") or {}
    windows = projection.get("metric_windows") or {}
    prior_windows = projection.get("prior_windows") or {}
    slot_tasks = projection.get("slot_tasks") or {}
    slot_stats = projection.get("slot_stats_channels") or {}
    slot_windows = projection.get("slot_metric_windows") or {}
    slot_prior = projection.get("slot_prior_windows") or {}
    deliveries = projection.get("deliveries") or {}

    for item in items:
        if not isinstance(item, dict) or item.get("status", "active") != "active":
            continue
        field = item.get("field")
        op = item.get("op")
        want_tasks = _entry_tasks(item)
        want_slots = _entry_slots(item)

        if field == "stats.channels":
            want = list(item.get("value") or [])
            if slot_stats or (slot_tasks and stats):
                checked_slots = [
                    sk for sk, t in slot_tasks.items()
                    if (not want_slots or sk in want_slots)
                    and (not want_tasks or t in want_tasks)
                ]
                if checked_slots:
                    for sk in checked_slots:
                        issue = _check_channel_list(
                            field, op, want, slot_stats.get(sk), task=slot_tasks.get(sk), slot=sk
                        )
                        if issue:
                            issues.append(issue)
                    continue
            targets = want_tasks or task_order
            for task in targets:
                issue = _check_channel_list(field, op, want, stats.get(task), task=task)
                if issue:
                    issues.append(issue)

        elif field == "display.channels":
            want = [str(x) for x in (item.get("value") or [])]
            actual = projection.get("display_channels")
            if actual is None:
                if want:
                    issues.append({"field": field, "missing": want, "actual": None})
                continue
            actual_list = [str(x) for x in actual]
            if [x.casefold() for x in actual_list] != [x.casefold() for x in want]:
                issues.append({
                    "field": field,
                    "missing": [w for w in want if w.casefold() not in _casefold_set(actual_list)],
                    "actual": actual_list,
                })

        elif field == "metrics.window_s":
            names = [item["name"]] if item.get("name") else None
            want = item.get("value")
            if slot_windows and slot_tasks:
                checked_slots = [
                    sk for sk, t in slot_tasks.items()
                    if (not want_slots or sk in want_slots)
                    and (not want_tasks or t in want_tasks)
                ]
                if checked_slots:
                    for sk in checked_slots:
                        issues.extend(_check_window_map(
                            op, names, want, slot_windows.get(sk), slot_prior.get(sk),
                            task=slot_tasks.get(sk), slot=sk,
                        ))
                    continue
            targets = want_tasks or task_order
            for task in targets:
                issues.extend(_check_window_map(
                    op, names, want, windows.get(task), prior_windows.get(task), task=task,
                ))

        elif field == "metrics.windows" and op == "preserve":
            targeted = projection.get("targeted_tasks") or []
            for task in [t for t in want_tasks if t in targeted]:
                issues.append({"field": field, "task": task, "missing": ["unchanged"], "actual": "changed"})

        elif field == "delivery.mne_script" and op == "forbid_create":
            status = deliveries.get("mne_script")
            requested = set(projection.get("requested_deliverables") or [])
            if (status in {"pending", "requested"} and status != "fresh") or "mne_script" in requested:
                issues.append({"field": field, "missing": ["not_requested"], "actual": "requested"})

    if phase == "persist" and projection.get("heterogeneous_windows"):
        if projection.get("window_policy", "uniform") != "individualized":
            issues.append({
                "field": "metrics.windows",
                "missing": ["uniform_or_authorized_individualized_policy"],
                "actual": projection["heterogeneous_windows"],
            })

    return issues


def mismatch_receipt(issues: list[dict], *, phase: str = "proposal") -> dict:
    return {
        "error_code": "request_coverage_mismatch",
        "issues": issues,
        "phase": phase,
        "required_action": "repair_proposal",
        "retryable": True,
        "committed": False,
    }
