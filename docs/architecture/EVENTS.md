# Session events and projections

SessionStore serializes changes under the existing per-session lock. `session.json` serves all existing readers. The append-only local journal records a monotonic sequence, event identity, event type, time and change payload. Opening a version-one snapshot is read-only. Writers reconcile interrupted writes before committing a new event. Internal paths and local evidence stay in the workspace.

| Event | Producer | Projection |
|---|---|---|
| session.created, session.updated | SessionStore | Create or update the legacy snapshot and preserve unknown fields |
| card.pending | Runner or request handler | Add card keyed by card_id, job, gate and upstream stamp |
| card.acted | Explicit GUI or CLI decision | Store receipt, decision level and rejected event UIDs, resume to the next gate |
| card.expired | Upstream validation | Record stale upstream identity and reason |
| focus.selected | Workbench | Record the user-selected canvas and owner |
| focus.proposed | Model or workspace | Store handoff for user action |
| focus.accepted, focus.dismissed | User | Apply proposed focus on acceptance, consume handoff |

`review_level` is `human_verified` on explicit signature. `policy_automated` is reserved. `eh_event_uid` identifies an epoch across display reordering. A legacy rejection index is interpreted against the reviewed artifact. A saved browser edit is acknowledged exactly once. `ica_fit_sha256` binds component indices to a particular fit.

Synthetic sequence: inspect `REC-1`, open an intake card on `JOB-0001`, record the human decision, then publish the next pending card. The previous receipt remains in the journal after restart.

Each row carries `sequence`, `event_id`, `time`, `type`, `detail`, `patch` and `deleted`. Replay applies top-level deletions, replacements and list appends in sequence order. The snapshot saves the last event under `journal_head`, allowing a reader to recover the latest event even if the matching journal insert was interrupted. A legacy snapshot acquires a journal on its first mutation.
