# Resting-state PSD and quality control

Start with `inspect_context` for resting-state windowed Epochs. Check the evidence for eyes-open or eyes-closed state, sampling rate, bad segments, valid window count, channels and frequency bands. Never assume that a recording without events is eyes closed, and never infer the paradigm from a spectral peak alone.

Use the confirmed window, reference and spectral estimation settings. If the state is unclear or the available frequency range cannot support a requested band, explain what evidence is missing. If connectivity is also reported, show its effective rank and `rank_deficient` flag; a power spectrum is not connectivity.

Deliver absolute or relative power with units, input version and quality flags. Run the analysis from the research workbench, not through an ERP tool. Carry `expected_refs` and a stable `idempotency_key` for submissions and retries; never sign off human review.
