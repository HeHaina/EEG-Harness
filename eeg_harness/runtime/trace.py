"""Project tool turns onto privacy-safe sanitized records for debugging and SFT traces."""
import json
import re
from ..agent.intent import sanitize_research_prompt


KEYS = set('request records record status n_channels sfreq operators name arguments operator parameters spec freqs n_cycles channels rois bands windows mode bounds format table_id source baseline_mode baseline_ms analysis_goal preprocess epoching deliverables conditions tmin tmax enabled filter l_freq h_freq notch resample reference exclude_channels run_ica ica n_components method artifact_detector iclabel_thresholds patch epoch_qc_uv epoch_qc_mode run left right requested slots active mentioned tables adopted candidates n_epochs review error id kind count phase goal input job_ids observation pipeline_capabilities study_measurement_operators numeric_event_counts accepted_parameter_keys slot task state pending_gate notes study_report downstream_analyses'.split())
VALUES = set('csv none subtract db percent zscore pending cancelled fresh stale deferred accepted replace keep_copy erp motor_imagery resting preprocess_only clean_raw word_report erp_figures mi_erd_ers_figures stats_table tensor mne_script extract_tfr summarize_tfr extract_spectral extract_mi extract_connectivity export_tables preprocess ica_review apply_ica build_epochs compute_erp compute_metrics generate_report inspect_inputs query_capabilities propose_plan read_ledger update_deliverables fork_slot_rework adopt_slot_version diff_results propose_measurement proposed awaiting_confirmation awaiting_plan_confirm awaiting_action_confirm delivered clarify already_confirmed fastica infomax average mne_icalabel rule_based readable budget_exhausted model_finished awaiting_user cancelled no_progress model_error unknown stopped request_coverage_mismatch repeated_failed_call invalid_tool_arguments invalid_or_unredacted_arguments unsafe_tool_receipt heterogeneous_metric_windows delivery_followup_pending delivery_already_registered different_or_unknown_slots stale_plan unknown_tool invalid_measurement'.split())


VALUES.update("""
    heterogeneous_metric_windows delivery_followup_pending stale_plan stale_proposal rework_not_adopted empty_delivery_change
    delivery_already_registered decision_already_resolved delivery_request_registered
    v3_started cohort_updated registered ask_decision configure_study inspect_workspace inspect_ledger
    inspect_sources search_operators propose_pipeline propose_focus hold_sources feature_table_csv
    outside_requested_scope unknown_plot_channel signal_qc_blocked invalid_selection human_gate_mandatory
    unknown_operator unknown_parameters missing_parameters unsupported_output unknown_slot unknown_record
    missing_feature_spec invalid_window_range request_coverage_mismatch different_or_unknown_slots
    incomplete_study_mapping conflict_with_registered_semantics uniform individualized
    summarize_registered_changes use_confirmed_values change_arguments_or_ask_decision_or_report_gap
    same_slot_candidates use_two_JOB_handles_from_same_slot fix_arguments unknown_job_handle
    diff_unavailable unknown_run
""".split())


def project(value):
    if isinstance(value,dict):
        return {(k if (k in KEYS or k in VALUES or re.fullmatch(r'[A-Za-z0-9_ -]{1,32}', str(k))) else 'field_'+str(i)):project(v) for i,(k,v) in enumerate(value.items())}
    if isinstance(value,list):
        return [project(v) for v in value[:128]]
    if isinstance(value,str):
        if value in VALUES or re.fullmatch(r'(?:REC-|run_|slot_)\d+|(?:MT|ST)-[a-f0-9]{24}|(?:[FCOPT]z|[FCPOT][1-9]|CB[12]|M[12]|HEO|VEO|EKG|EMG|Trigger)',value):
            return value
        return sanitize_research_prompt(value) or '[redacted]'
    return value


def write(sessions,sid,mid,*,observation=None,calls=(),receipts=(),message=None,step=None):
    record = dict(session_id=sid,turn_id=mid,step_index=step,observation=project(observation or {}),
                  model_tool_calls=[{'name':name,'arguments':project(args)} for name,args in calls],
                  validated_receipts=[project(r) for r in receipts],
                  final_message=project(message) if message else None)
    with sessions._session_lock(sid):
        with sessions._path(sid).with_name('runtime_trace.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
