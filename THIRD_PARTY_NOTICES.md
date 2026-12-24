# Third-Party Notices

EEG-Harness is distributed as source code, and as source or wheel distributions
that contain only its own source files. It does not vendor or redistribute
third-party library binaries, proprietary acquisition SDKs, model weights, or
human EEG recordings. Installing runtime or optional dependencies obtains those
packages separately from their upstream publishers under their own licenses.

## Runtime and Optional Dependencies

| Package | License | Role |
|---|---|---|
| NumPy | BSD-3-Clause (upstream tree also includes 0BSD, MIT, Zlib, and CC0-1.0 components) | Array computation |
| SciPy, pandas, scikit-learn, statsmodels | BSD-3-Clause | Signal processing, tabular data, and statistical models |
| threadpoolctl (transitive via scikit-learn) | BSD-3-Clause | BLAS/OpenMP thread-pool control in reproducible benchmarks |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) | Waveform, topomap, and spectral figures |
| Pillow | MIT-CMU (Historical Permission Notice and Disclaimer) | Image composition and preview rendering |
| MNE-Python, MNE-ICALabel (optional `iclabel`), AutoReject (optional `autoreject`) | BSD-3-Clause | Electrophysiology I/O, ICA classification, and trial/channel proposals |
| Jinja2 | BSD-3-Clause | Template tag preflight and rendering support |
| h5py (optional `desktop`), psutil, uvicorn | BSD-3-Clause | HDF5/MAT readers, resource preflight, and local HTTP server |
| pymatreader (optional `desktop`) | BSD-2-Clause | MATLAB structure loading |
| FastAPI, pydantic, python-docx, openpyxl, ONNX Runtime (optional `iclabel`), pytest (optional `dev`) | MIT | Local API, schema validation, Office exports, and test suite |
| pyreadstat (optional `spss`) | Apache-2.0 | Optional SPSS `.sav` wide-table export |
| docxtpl | LGPL-2.1-only | `.docx` placeholder template rendering |
| PySide6 (optional `desktop`) | LGPL-3.0-only, GPL-3.0-only, or Qt Commercial (at the recipient's option) | Desktop Qt user interface |

## LGPL Components and Frozen Binary Distributions

This repository distributes source code only and does not bundle `PySide6`
(`LGPL-3.0`) or `docxtpl` (`LGPL-2.1-only`). Installing them from PyPI or conda
is an independent transaction under their respective licenses, and the
Apache-2.0 license of EEG-Harness does not alter their terms.

If you package and distribute a standalone frozen desktop build (for example, a
single-folder or installer build produced with PyInstaller or briefcase) that
bundles `PySide6`/Qt libraries or `docxtpl`, you must include the applicable
LGPL-3.0 and LGPL-2.1 license texts, preserve upstream copyright notices, and
provide a documented mechanism allowing end users to replace or relink the
LGPL-covered libraries. Revise this notice accordingly in any binary distribution.

## Public Benchmark Datasets & Derived Resource Bundle

The verification scripts under `benchmarks/` evaluate numerical fidelity,
provenance preservation, and human-gate contracts against publicly hosted
datasets. Continuous/single-trial human EEG recordings (`.set`, `.fdt`, `.edf`, `.fif`)
are **not** redistributed by this repository.

The built-in `eeg_harness/resources/erp_core_p3/` package resource bundles only
precomputed, derived aggregate ERP waveform matrices, KDE sensitivity CSV summaries,
and 2D sensor coordinates for zero-config offline showcase inspection under the
upstream dataset's **CC BY 4.0** attribution below; full continuous/ICA/epoch replay
requires either a locally installed demonstration pack or the user's own local copy
of the source EEGLAB files:

- **PhysioNet EEG Motor Movement/Imagery Dataset (`eegmmidb`, v1.0.0)**
  - Authors: Gerwin Schalk, Dennis J. McFarland, Thilo Hinterberger, Niels Birbaumer, and Jonathan R. Wolpaw (2004), *IEEE Transactions on Biomedical Engineering*, 51(6), 1034-1043; hosted on PhysioNet (Goldberger et al., 2000, *Circulation*, 101(23), e215-e220).
  - License: Open Data Commons Attribution License v1.0 (`ODC-By 1.0`).
- **OpenNeuro Auditory Oddball Dataset (`ds003061`, v1.1.1)**
  - Author: Arnaud Delorme (2021), OpenNeuro (`doi:10.18112/openneuro.ds003061.v1.1.1`).
  - License: Creative Commons CC0 1.0 Universal Public Domain Dedication (`CC0 1.0`).
- **ERP CORE P3 Active Visual Oddball Dataset**
  - Authors: Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart, and Steven J. Luck (2021), *NeuroImage*, 225, 117465 (`doi:10.1016/j.neuroimage.2020.117465`).
  - License: Creative Commons Attribution 4.0 International (`CC BY 4.0`).
