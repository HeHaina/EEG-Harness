# Subject-level statistics review

Start with `inspect_context` and review the frozen Study, measurement table or tensor. Verify subjects, repeated recordings, unit of analysis, contrast direction, covariates, missing cells and correction scope. Reuse a researcher-approved design only while its input versions remain unchanged.

Exploratory pointwise p-values are not cluster-corrected p-values, and trials must not be treated as independent subjects. Resolve missing design information first. Stop on a rejected DesignCheck, mismatched review version, stale Study or researcher rejection. Never create, simulate or sign a human decision.

Deliver the study ID, inclusion and exclusion, model and correction scope, and versions bound to approval. Start statistical work from the research workbench. Carry `expected_refs` and a stable `idempotency_key` when submitting and retrying actions.
