"""Pre-execution validation. Model input cannot grant review or change frozen evidence."""
from ..application.plan_composer import VALID_DELIVERABLES, normalize_plan_spec


class GuardError(ValueError):
    def __init__(self, code, **detail):
        super().__init__(code)
        self.receipt = dict(error_code=code, **detail)


def check_authority(value):
    if isinstance(value, dict):
        if value.keys() & {"selected_records", "bindings", "verified_study_intake", "skip_gates", "skip_intake_gate", "review_level", "human_verified", "decided_by", "overwrite_confirmed", "auto_confirm_intake_from_user", "requires_review", "mandatory_gate", "gates", "request_constraints", "request_coverage", "window_policy_confirmed"}:
            raise GuardError("human_gate_mandatory")
        for nested in value.values():
            check_authority(nested)
    if isinstance(value, list):
        for nested in value:
            check_authority(nested)


def check_plot_channel(options, records, excluded=()):
    requested = [options["channel"]] if "channel" in options else options.get("channels", [])
    if not requested:
        return
    names = []
    dropped = {name.casefold() for name in excluded}
    for row in records:
        if "channels" not in row:
            continue
        names.append({c["channel"] for c in row["channels"]
                      if c["role"] in {"scalp", "no_coordinates", "mastoid"}
                      and c["channel"].casefold() not in dropped})
    if not names:
        return
    common = set.intersection(*names)
    resolved = []
    for name in requested:
        matches = [ch for ch in common if ch.casefold() == name.casefold()]
        if len(matches) != 1:
            raise GuardError("unknown_plot_channel", available=sorted(common), required_action="ask_decision")
        resolved.append(matches[0])
    if "channel" in options:
        options["channel"] = resolved[0]
    else:
        options["channels"] = resolved


def check_epoch_dependencies(spec):
    if spec.get("epoching", {}).get("enabled") is not False:
        return
    analyses = set(spec.get("downstream_analyses", []))
    outputs = set(spec.get("deliverables", []))
    if analyses & {"mi_erd_ers", "erp"} or outputs & {"mi_erd_ers_figures", "erp_figures"}:
        raise GuardError("event_epochs_required",
                         required_action="stop_if_requested_window_unsupported_do_not_substitute_fixed_epochs")


def check_plan(raw, records, study):
    check_authority(raw)
    if set(raw.get("deliverables", [])) - VALID_DELIVERABLES:
        raise GuardError("unknown_deliverable", allowed=sorted(VALID_DELIVERABLES))
    spec = normalize_plan_spec(raw)
    check_epoch_dependencies(spec)
    excluded = {row["record"] for row in study.get("excluded_records", [])}
    mappings = {t["record"]:t["event_map"] for subject in study.get("subjects", []) for t in subject["tasks"]}
    active = [row for row in records if row["record"] not in excluded]
    if not active:
        raise GuardError("no_active_records")
    check_plot_channel(spec.get("plot_options", {}), active, spec["preprocess"].get("exclude_channels", []))
    ep = spec["epoching"]
    prep = spec["preprocess"]
    filters = [prep.get("filter")]
    if prep.get("wideband_ica_anchor"):
        filters.append(prep.get("wideband_filter"))
    highpass = all(float((flt or {}).get("l_freq") or 0) >= 0.1 for flt in filters)
    blocked = []
    for row in active:
        if row.get("status") != "readable":
            raise GuardError("unresolved_intake", record=row["record"], status=row.get("status"))
        codes = row.get("qc_blocking_codes")
        offset = row.get("dc_only_blocking") or row.get("baseline_drift")
        if codes and not (codes == ["unit_calibration_required"] and offset):
            blocked.append({"record": row["record"], "issues": codes})
    if blocked:
        raise GuardError("signal_qc_blocked", **blocked[0], blocked=blocked,
                         required_action="confirm_deferral_then_compose_remaining_slots")
    for row in active:
        ref = row["record"]
        if (row.get("baseline_drift") or row.get("dc_only_blocking")) and not highpass:
            raise GuardError("highpass_required", record=ref, required_action="confirm_highpass_or_defer")
        for flt in (prep.get("filter"), prep.get("wideband_filter")):
            if not flt:
                continue
            high = flt["h_freq"]
            if high >= min(row["sfreq"], prep.get("resample", row["sfreq"])) / 2:
                raise GuardError("nyquist_limit", record=ref, sfreq=row["sfreq"])
            if row.get("pre_filtered_lowpass_hz") and high > row["pre_filtered_lowpass_hz"] + .001:
                raise GuardError("irreversible_upstream_lowpass", record=ref, upstream_hz=row["pre_filtered_lowpass_hz"])
        if ep["enabled"] and not spec.get("resting") and spec["analysis_goal"] != "resting":
            mapping = mappings.get(ref) or ep.get("conditions")
            if mappings.get(ref) and ep.get("branches"):
                registered = {code for group in mapping.values() for code in group}
                branch_codes = {code for branch in ep["branches"] for group in branch["event_map"].values() for code in group}
                if branch_codes - registered:
                    raise GuardError("branch_outside_task_mapping", record=ref, codes=sorted(branch_codes - registered),
                                     required_action="use_registered_task_maps_without_global_branches")
            if mappings.get(ref) and ep.get("conditions") and not ep.get("branches"):
                proposed = {code for group in ep["conditions"].values() for code in group}
                registered = {code for group in mapping.values() for code in group}
                if proposed != registered:
                    raise GuardError("condition_scope_conflict", record=ref, registered=sorted(registered),
                                     proposed=sorted(proposed), required_action="align_study_or_omit_global_conditions")
            if not mapping and not ep.get("branches"):
                raise GuardError("missing_event_semantics", record=ref)
            missing = {code for codes in (mapping or {}).values() for code in codes} - row.get("event_histogram", {}).keys()
            if missing:
                raise GuardError("unobserved_event_codes", record=ref, codes=sorted(missing))
    # Only the subsequent, explicit plan confirmation authorizes this declaration.
    tasks = {t["record"]: t for subject in study.get("subjects", []) for t in subject["tasks"]}
    resting = bool(spec.get("resting") or spec["analysis_goal"] == "resting")
    def resolved(row):
        if (row.get("qc_status") != "ok" or row.get("qc_blocking_codes") or row.get("claim_differences")
                or not row.get("scalp_count") or row.get("object_type") != "raw"):
            return False
        excluded_channels = set(spec["preprocess"].get("exclude_channels", []))
        if set(row.get("no_position_channels", [])) - excluded_channels:
            return False
        if spec["preprocess"].get("reference") == "linked_mastoids" and len(row.get("mastoid_channels", [])) != 2:
            return False
        if resting:
            return row.get("eventless_continuous") is True
        task = tasks.get(row["record"])
        if not task or not ep["enabled"] or ep.get("branches"):
            return False
        codes = [code for group in task['event_map'].values() for code in group]
        codes.extend(task.get('response_codes', []))
        codes.extend(task.get('ignored_codes', []))
        return bool(task['event_map']) and len(codes) == len(set(codes)) and set(row['event_histogram']) == set(codes)

    spec["skip_intake_gate"] = all(resolved(row) for row in active)
    if spec["skip_intake_gate"]:
        spec["verified_study_intake"] = True
    return spec
