# ERP difference wave

Use this skill for descriptive comparisons of two conditions in fixed Epochs. Start with `inspect_context`, then use the researcher-confirmed event meanings and channel candidates. Confirm the subtraction direction explicitly; “target minus standard” always orders target before standard. If the direction is unspecified, ask. For motor imagery, T1/T2 meanings must be confirmed for each recording and run; never infer limb identity across runs or approve a mapping from a filename.

Use the confirmed conditions, electrode and window. Check whether a high-pass filter and a short prestimulus baseline could interact, and report the number of trials lost as well as valid trials in each condition. Stop for conflicting event meanings or stale versions and let the user choose the version. Carry `expected_refs` unchanged when submitting and reuse the same `idempotency_key` on retries.

Deliver the condition order, valid and excluded trial counts, window mean, units and result ID. Do not add a significance test automatically or sign off human review.
