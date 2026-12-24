"""Fixed provider interface. Detailed pipeline contracts are fetched on demand."""
from jsonschema import Draft202012Validator
from .guards import GuardError


def obj(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def array(items, **bounds):
    return dict(type="array", items=items, **bounds)


def choices(*values):
    return dict(type="string", enum=list(values))


text = {"type": "string", "minLength": 1}
flag = {"type": "boolean"}
fields = {"type": "object"}
strings = array(text)
option = obj(dict(id=text, label=text, description=text, recommended=flag), ("id", "label"))
question = obj(dict(id=text, question=text, category=choices("anomaly_triage", "missing_semantics", "declaration_conflict", "parameter_choice"),
                    field=choices("stats.channels", "display.channels", "metrics.window_s", "event_map", "reference"),
                    tasks=strings, slots=strings, window=text, reason=text,
                    options=array(option, minItems=1), allow_custom=flag, multiple=flag), ("id", "question", "options"))
task = obj(dict(task=text, record=text, event_map={"type":"object", "additionalProperties":array(text, minItems=1)}, response_codes=strings, ignored_codes=strings), ("task", "record", "event_map"))
subject = obj(dict(subject=text, tasks=array(task, minItems=1)), ("subject", "tasks"))
CONTRACTS = {
    "inspect_sources": obj(dict(records=array(text, minItems=2, maxItems=2, uniqueItems=True)), ("records",)),
    "hold_sources": obj(dict(records=array(text, minItems=2, uniqueItems=True)), ("records",)),
    "inspect_workspace": obj(dict(
        detail_level=choices("summary", "events", "channels", "qc"),
        records=array(text, minItems=1, uniqueItems=True),
        event_pairs=array(obj({"from": text, "to": text}, ("from", "to")), minItems=1, maxItems=32, uniqueItems=True))),
    "inspect_ledger": obj(dict(scope=choices("slots", "study_spec", "deliverables", "facts", "diff", "goal"), target_slots=strings, compare_pair=array(text, minItems=2, maxItems=2))),
    "search_operators": obj(dict(category=text, query=text)),
    "ask_decision": obj(dict(settled_summary=strings, questions=array(question, minItems=1, maxItems=4)), ("questions",)),
    "configure_study": obj(dict(subjects=array(subject, minItems=1), excluded_records=array(obj(dict(record=text, reason=text), ("record", "reason")))), ("subjects",)),
    "propose_pipeline": obj(dict(scope=choices("cohort", "task", "slots"), mode=choices("compose", "patch", "append"), target_slots=strings, target_tasks=strings, spec_or_patch=fields), ("scope", "mode", "spec_or_patch")),
    "update_deliverables": obj(dict(
        changes={"type":"object", "additionalProperties": choices("pending", "cancelled", "deferred")},
        plot_options=fields,
        tensor_options=obj(dict(conditions=array(text, minItems=1, uniqueItems=True),
                                labels={"type": "object", "minProperties": 1,
                                        "additionalProperties": {"type": "integer"}})),
    ), ("changes",)),
    "propose_focus": obj(dict(slot=text, view_type=text, phase={"type":"integer"}, channel=text), ("view_type",)),
}
DESCRIPTIONS = {
    "inspect_sources": "Compare two mounted raw REC records locally for possible repeated acquisition. Reports normalized EEG overlap, event timeline and file equality. Never infer subject identity from matching measurements.",
    "hold_sources": "Only when the user explicitly requests a pending identity review, register the related mounted REC handles as one pending group. Keeps each source separate. No analysis, event mapping, subject assignment or merge. Only the worklist can release a hold.",
    "inspect_workspace": "Read measured, anonymized input facts. Filter records by REC handles. Use detail_level=events for code counts. For timing supply event_pairs [{from: earlier code, to: later code}] with detail_level=events to get directed_intervals in ms for the selected records. Check incomplete_records. Reverse transitions have a different meaning. These describe consecutive distinct samples after excluding bookkeeping candidates and record markers. Multi-code samples break adjacency. Check coverage before drawing conclusions about trial boundaries. n_eeg_channels counts channels marked EEG in the source, n_located counts EEG positions, scalp_count counts channels assigned the scalp role. Missing coordinates do not imply missing signals. For baseline_drift, preserve the input units, require intake review and high-pass filtering with post-filter QC. Do not infer a scale correction from drift.",
    "inspect_ledger": "Use slots for target IDs, measured QC thresholds and epoch counts for each version, goal for outstanding work, facts for measured results including continuous input vs active FIF annotation counts, label order and timing after resampling. diff requires two JOB handles from the same slot, only to compare versions.",
    "search_operators": "Use query=compose to see initial plan fields. Query an operator for its parameter schema.",
    "ask_decision": "Ask only unresolved questions, then pause. Identify field, tasks, slots, window and reason when known. Mark conflicting evidence as declaration_conflict.",
    "configure_study": "Bind all records to subjects and tasks. To temporarily process a subset of an existing study, keep the registered mapping and use propose_pipeline(mode=compose, scope=slots, target_slots=[...]). Use condition names as keys and code strings as values in arrays. Use response_codes for count-only codes (仅核数), including responses absent from individual recordings. Reserve ignored_codes for discarded markers. Do not overlap roles.",
    "propose_pipeline": "compose: plan for mounted records. Use plot_options.channels for all requested ERP/MI electrodes in order, channel for a single electrode. For different task mappings use configure_study, omit global conditions and branches. Epoching has fixed tmin/tmax in seconds per branch. Variable per-trial endpoints are unsupported. Do not substitute fixed windows without confirmation. epoching.plot_window is seconds. patch: direct changed fields, e.g. epoch_qc_uv, epoch_qc_mode (fixed for absolute amplitude), erp.aggregator. To revise statistics windows use patch with metric_windows (complete replacement map of window name to [start,end] in seconds). Inspect slots first. Use scope=task and target_tasks for a task subset. Keep unaffected windows. Do not recompose. When a request combines mode=patch rework with display or deliverable edits, also call update_deliverables (after propose_pipeline in the same turn or when prompted) to stage the follow-up delivery until adoption. append: operator, parameters and format=csv. Use task or slots for subsets. Pauses for confirmation.",
    "update_deliverables": "Check measured channels first. Ask before correcting an unavailable channel. For display only, use changes={} and plot_options with channel (one), channels (ordered ERP/MI list), tmin_ms or tmax_ms. Edit requested outputs by status. For descriptive ERP mean amplitudes and trial counts use feature_table_csv on existing ERP waveforms without feature operators. The current windows in seconds are in inspect_ledger(scope=slots) parameters.metric_windows_s. With feature operators, feature_table_csv exports those features. stats_table requires a study statistics protocol. For adopted epochs use changes={tensor: pending} and tensor_options to select or relabel tensor rows independently of figures. Use exact condition names from inspect_ledger study_spec. conditions is an allowlist retaining codes. labels maps every included condition to an integer, sharing a value merges classes. Options replace earlier tensor settings. Pass {} to restore all original labels.",
    "propose_focus": "Suggest a view without switching the user's workbench.",
}
TOOLS = [{"type":"function", "function":{"name":name, "description":DESCRIPTIONS[name], "parameters":schema}} for name,schema in CONTRACTS.items()]


def validate(name, args):
    if name not in CONTRACTS:
        raise GuardError("unknown_tool", allowed=sorted(CONTRACTS),
                         required_action="use_one_of_the_declared_tools")
    schema = CONTRACTS[name]
    error = next(Draft202012Validator(schema).iter_errors(args), None)
    if not error:
        return
    path = ".".join(map(str, error.absolute_path))
    allowed = []
    value = getattr(error, "validator_value", None)
    if isinstance(value, list):
        allowed = list(value)
    raise GuardError(
        "invalid_tool_arguments",
        schema_error="invalid_arguments:" + path + ":" + str(error.validator),
        tool=name,
        path=path,
        validator=error.validator,
        allowed=allowed,
        properties=sorted((schema.get("properties") or {}).keys()),
        required=list(schema.get("required") or []),
        required_action="fix_arguments",
    )
