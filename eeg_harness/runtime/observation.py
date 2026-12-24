"""Project the mounted session into stable, provider-safe objects."""
from pathlib import Path
from ..agent.planner import find_paths
from ..application.cohort_state import get_adopted_slots
from ..intake.profiler import intake_profile_v2
from ..agent.intent import sanitize_research_prompt
from .handles import HandleRegistry


def prepare(ws, sid, text):
    sessions = ws.sessions
    draft = sessions.get(sid)["draft"]
    paths = list(dict.fromkeys(str(Path(p).resolve()) for p in find_paths(text.replace('`','"')) if Path(p).is_absolute() and Path(p).exists()))
    if paths and not draft.get("input"):
        draft = sessions.update_draft(sid, input=paths[0], worklist_paths=paths)["draft"]
    registry = HandleRegistry(draft.get("handle_map", {}))
    mount = draft.get("mount_id")
    cached = draft.get("agent_profile") or {}
    incomplete_profile = any(
        (row.get("object_type") == "raw" and row.get("status") == "readable"
         and not {"n_eeg_channels", "n_located", "adjacent_events", "baseline_drift"} <= row.keys())
        or (row.get("status") == "missing_companion" and "companion_extensions" not in row)
        for row in cached.get("records", [])
    )
    if draft.get("input") and (not cached or draft.get("agent_profile_mount") != mount or incomplete_profile):
        items = ws.inspect_session_input(sid)
        profile, aliases = intake_profile_v2(items, handle_registry=registry)
        with sessions._session_lock(sid):
            session = sessions.get(sid)
            current = session["draft"]
            if current.get("mount_id") != mount:
                raise ValueError("mount_changed")
            current.update(handle_map=registry.table, agent_profile=profile, agent_profile_mount=mount,
                           intake_aliases=aliases, intake_profile=profile)
            sessions._save(session, "runtime.profiled")
    session = sessions.get(sid)
    profile = session["draft"].get("agent_profile", {})
    slots = []
    jobs = {r["job_id"]:registry.bind("JOB", r["job_id"]) for r in session.get("runs", [])}
    for row in get_adopted_slots(ws,sid) if jobs else []:
        jid = row["adopted_job_id"]
        path = ws.store.load_plan(jid).input_root
        topology = registry.topology(path) if path else {}
        subj = topology.get("subject_handle") or registry.bind("SUBJ", row['subject_id'])
        slot = topology.get("slot") or registry.bind("SLOT", row['slot_key'])
        task = topology.get("task_hint", "unknown")
        declared = draft.get("runtime_state", {}).get("agent_study", {})
        known_tasks = {t["task"] for s in declared.get("subjects", []) for t in s["tasks"]}
        if row["task"] in known_tasks:
            task = row["task"]
        elif row["task"] and task == "unknown":
            task = registry.bind("PARADIGM", row["task"])
        if any(existing["slot"] == slot for existing in slots):
            slot = registry.bind("SLOT", row["slot_key"])
        slots.append(dict(slot=slot, subject=subj, task=task, adopted=jobs[jid],
                          candidates=[jobs[j] for j in row["candidates"] if j in jobs], state=ws.store.load_job(jid)["state"]))
    with sessions._session_lock(sid):
        latest = sessions.get(sid)
        if latest["draft"].get("mount_id") != mount:
            raise ValueError("mount_changed")
        latest["draft"]["handle_map"] = registry.table
        sessions._save(latest)
    aliases = session.get("draft", {}).get("intake_aliases", {})
    for record_path, handle in aliases.get("record", {}).items():
        if record_path:
            text = text.replace(record_path, handle)
    for path in sorted(paths,key=len,reverse=True):
        text = text.replace(path, "[目录]")
    return registry, profile, slots, registry.sanitize(text), mount
