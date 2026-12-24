# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

"""Random-intercept MixedLM; fixed effects are explicit columns, never executable formulas."""

import numpy as np
import pandas as pd
from statsmodels.regression.mixed_linear_model import MixedLM


def prepare(studies, sid, mt, *, filters, conditions, covariates=None):
    if not filters or not set(filters) <= set(
        ("roi", "method", "band", "window_name", "connectivity", "baseline_mode")
    ):
        raise ValueError("Select one MT measure")
    if len(conditions) < 2 or len(set(conditions)) != len(conditions):
        raise ValueError("Specify ordered conditions")
    covariates = covariates or []
    if len(set(covariates)) != len(covariates):
        raise ValueError("Duplicate covariates")
    members = {m["job_id"]: m for m in studies.load(sid)["payload"]["members"]}
    rows = [
        r
        for r in mt["rows"]
        if r["condition"] in conditions
        and all(r.get(k) == v for k, v in filters.items())
    ]
    if (
        len(
            {
                (
                    r["method"],
                    r["roi"],
                    r.get("band"),
                    r["window_name"],
                    r["unit"],
                    r.get("connectivity"),
                )
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("Select exactly one measure and unit")
    y, groups, design, missing = [], [], [], []
    seen = set()
    for r in rows:
        key = (r["subject_id"], r["condition"])
        if key in seen:
            raise ValueError(
                "Duplicate subject-condition cell; aggregate or select session first"
            )
        seen.add(key)
        if r["value"] is None or "below_min_trials" in r.get("flags", []):
            missing.append(list(key))
            continue
        m = members[r["job_id"]]
        x = [1.0] + [float(r["condition"] == c) for c in conditions[1:]]
        for k in covariates:
            x.append(float(m["covariates"][k]))
        design.append(x)
        groups.append(key[0])
        y.append(r["value"])
    names = (
        ["intercept"]
        + [f"condition[{c}]" for c in conditions[1:]]
        + [f"covariate[{k}]" for k in covariates]
    )
    x = pd.DataFrame(design, columns=names)
    if (
        len(set(groups)) < 3
        or len(y) <= len(names)
        or len(y) == len(set(groups))
        or not np.isfinite(x).all().all()
        or np.linalg.matrix_rank(x) != len(names)
    ):
        raise ValueError(
            "Insufficient independent subjects or rank-deficient fixed effects"
        )
    absent = {(m["subject_id"], c) for m in members.values() for c in conditions} - seen
    return (
        np.asarray(y),
        x,
        np.array(groups),
        sorted(missing + [list(k) for k in absent]),
    )


def fit(prepared):
    y, x, groups, missing = prepared
    import warnings

    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        model = MixedLM(y, x, groups=groups).fit(reml=True, method="powell", disp=False)
    if not model.converged:
        raise ValueError("MixedLM did not converge")
    ci = model.conf_int()
    rows = [
        {
            "term": k,
            "estimate": float(model.fe_params[k]),
            "se": float(model.bse[k]),
            "p": float(model.pvalues[k]),
            "ci95": ci.loc[k].tolist(),
        }
        for k in x.columns
    ]
    if not all(
        np.isfinite([r["estimate"], r["se"], r["p"], *r["ci95"]]).all() for r in rows
    ):
        raise ValueError("MixedLM covariance undefined")
    return {
        "model": "lmm",
        "random_effect": "subject_intercept",
        "reml": True,
        "rows": rows,
        "observations": len(y),
        "subjects": len(set(groups)),
        "missing_cells": missing,
        "random_intercept_variance": float(model.cov_re.iloc[0, 0]),
        "warnings": sorted({str(w.message) for w in notices}),
    }
