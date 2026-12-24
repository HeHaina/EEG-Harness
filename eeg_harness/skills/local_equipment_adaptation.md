# Adapting local equipment

Start with `inspect_context` and inspect actual channel names and count, zero-variance or disconnected channels, sampling rate, event table and supporting acquisition logs. A 64-channel amplifier may have only 32 connected channels; a portable 8- or 16-channel headset may lack enough neighbours for spherical interpolation. Never infer connected channels or stimulus meanings from filenames.

Create a reusable Protocol and intake rules with an explicit `drop` list for confirmed disconnected channels, `rename` rules for standard channel names, and an event mapping confirmed by a human against acquisition evidence and logs. Do not guess local digital trigger codes. Check the resulting plan and versions before applying it as a team standard.

For sparse montages, consider non-trial-dropping robust aggregation such as `trimmed_mean` or `kde` instead of blindly applying spherical interpolation; report the method and valid trial counts. Preserve human review gates, carry `expected_refs`, and reuse the `idempotency_key` on retries. Never sign off on behalf of a reviewer.
