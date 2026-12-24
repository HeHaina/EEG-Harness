# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import mne
import numpy as np

from eeg_harness.pipeline.steps import _fit_ica, step_apply_ica


def recording():
    rng = np.random.default_rng(37)
    # Two independent signals and two weak channels: 99% selects two ICs.
    data = rng.laplace(size=(4, 1200)) * np.array([1, .7, .01, .01])[:, None] * 1e-6
    return mne.io.RawArray(data, mne.create_info(list("ABCD"), 200, "eeg"), verbose=False)


def test_extended_infomax_variance_selection():
    fit = _fit_ica(recording(), {"method": "infomax", "n_components": .99,
                                 "fit_params": {"extended": True}}, 37)
    assert fit.n_components_ == 2 and fit.fit_params["extended"] is True


def test_deferred_reference_persisted_with_no_rejections(tmp_path):
    raw = recording()
    src = tmp_path / "original-raw.fif"
    raw.save(src, verbose=False)
    store = Mock()
    store.active_path.side_effect = lambda job, kind: src if kind == "raw" else None
    ctx = SimpleNamespace(state={"removed_components": []}, config={"reference": "average",
                          "reference_stage": "post_ica"}, work=tmp_path, job_id="J",
                          path=lambda name: tmp_path / name, store=store, add_artifact=Mock())
    step_apply_ica(ctx)
    out = mne.io.read_raw_fif(tmp_path / "clean_ica_raw.fif", verbose=False)
    expected = raw.copy().set_eeg_reference("average", verbose=False)
    np.testing.assert_allclose(out.get_data(), expected.get_data(), atol=1e-12)
    store.activate.assert_called_once_with("J", "raw", ctx.add_artifact.return_value)
