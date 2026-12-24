# Session commands

`CommandRegistry.dispatch(command_id, args, idempotency_key)` acts on one local session. Supply a non-empty key for the logical action. Reuse that key and the same arguments on transport retries. Reusing a key with different arguments raises `idempotency_conflict`. Returns are JSON objects. The command ledger records the key before invoking the handler. It saves the receipt on success. A previously interrupted review resumes from its card. For other interrupted commands, `command_interrupted_check_artifacts` prevents a duplicate while the operator checks the recorded artifacts.

| Command | JSON arguments | Suggested key | Review boundary |
|---|---|---|---|
| `inspect.intake` | `{}` | mount revision | Read current mounted evidence |
| `compile.study` | `subjects` array of `{id, tasks:[{task,record,event_map}]}`. Each map value is an array of code strings. | declaration digest | A change to a saved declaration produces a confirmation card |
| `apply.template` | Optional `template`, `conditions`, `filter`, `notch`, `resample`, `reference`, `epoch`, `epoch_branches`, `exclude_from_eeg`, `drop_channels`, `review_gates`, `study_report`, `metric_windows`, `epoch_qc_uv` | study, template version and overrides | Confirm intake before preprocessing |
| `run.measure` | `job_id`, `analysis_type`, optional `branch_id`, `channels`, `freqs`, `baseline`, `task`, `transition`, `rebound`; a contrast takes two `conditions`, `channel`, `window_ms` | reviewed input and options | New study jobs need accepted epochs |
| `run.stats` | `operation` is `overview` or `report` | study and frozen protocol | The report checks each member's statistics review |
| `export.deliverable` | `export_type` is `clean_raw`, `tensor`, `study_report`, `mne`, `word`, `stats` or `plot`. Supply `branch_id` for a selected tensor branch. | input set, format and branch | Study report exports a draft and a `report_final` card |
| `propose.focus` | `job_id`, optional `artifact_id`, `view_spec`, `phase`, `selection`, `origin` | proposal ID | The user can accept or dismiss |
| `accept.focus` / `dismiss.focus` | `handoff_id` | handoff ID and action | An old handoff raises `stale_handoff` |
| `review.submit` | `card_id`, `decision`, optional `applied`, `note`, `actor`, `advance` | `card_id:action_id` | Local human action, bound to the stored upstream stamp |
| `retry.job` | optional job selection | failed attempt ID | Existing gates remain active |

For `JOB-0001`, a selection can be submitted with `{"card_id":"CARD-1","decision":"modify","applied":{"remove":[2]}}`. Badge and menu clicks use the same decision. A pending epoch card accepts `rejected_uids`; old clients can send `rejected_indices`. Branch decisions go in `applied.branches` keyed by branch ID. Time windows use seconds except for fields explicitly named `window_ms`.

For a cohort report, inspect `report.docx` in the returned export directory. Submit its returned card ID via `review submit --card-id <card_id> --decision accept` or `review.submit`. The signed export records the digest of the reviewed draft. Repeating the export reuses the signed bundle while the scientific inputs and approvals match.
