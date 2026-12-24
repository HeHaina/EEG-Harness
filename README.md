# EEG-Harness

English | [简体中文](README.zh-CN.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
[![Release v0.1.0-beta](https://img.shields.io/badge/Release-v0.1.0--beta-orange.svg)](https://github.com/HeHaina/EEG-Harness/releases/tag/v0.1.0-beta)
![Offline-First](https://img.shields.io/badge/Mode-Offline--First-2F6F6D.svg)
![UI: en / zh-CN](https://img.shields.io/badge/UI-en%20%7C%20zh--CN-555555.svg)

**EEG-Harness** is a local-first desktop workbench for EEG and ERP technicians, clinical researchers, and multi-site laboratories working with heterogeneous recordings.

It is built like a dependable laboratory instrument rather than an opaque batch script: source recordings stay strictly read-only, mouse-driven waveform and ICA review stay fast and direct, automated preprocessing pauses at explicit human sign-off gates, and every delivered figure, table, report, and replay archive traces back to its exact inputs and operator decisions.

EEG-Harness runs **100% offline** with no language model required. Deterministic signal processing and statistics are handled by standard scientific Python libraries; optional LLM backends serve only as a plain-language command bar that compiles requests into inspectable, constraint-checked plans without ever seeing raw patient waveforms.

> **Scope notice:** EEG-Harness (`v0.1.0-beta`) is intended for research workflows and technician quality-control support. It is not a medical device and does not perform clinical diagnosis.

| Dark-Mode 64-ch Real Human EEG Workstation | End-to-End Chat: Prompt → Completed ERP Results |
| :---: | :---: |
| ![EEG-Harness dark-mode 64-ch waveform workstation](docs/assets/08-dark-mode-real-waveform.png) | ![EEG-Harness end-to-end Chat completed RunCard with inline ERP](docs/assets/01c-chat-completed-erp.png) |
| **Chat: Structured Questions & Settled Constraints** | **Chat: Live Pause at Human ICA Sign-Off Gate** |
| ![EEG-Harness Chat AskDecisionCard with settled constraints](docs/assets/01a-chat-ask-constraints.png) | ![EEG-Harness Chat awaiting manual ICA review with live topomaps](docs/assets/01b-chat-ica-gate.png) |
| **Chat: Multi-Subject Cohort Q&A & Group ERP** | **Delivery Center: Word Report Draft & 6 Exporters** |
| ![EEG-Harness Chat cohort Q&A with inline group ERP](docs/assets/01d-chat-cohort-qa.png) | ![EEG-Harness Delivery and Export Center preview](docs/assets/07-delivery-real-report.png) |

---

## What EEG-Harness Can Do (At a Glance)

| Area | Key Capabilities |
| :--- | :--- |
| **Data Intake & Formats** | `.edf`, `.bdf`, `.vhdr/.eeg/.vmrk`, `.set/.fdt`, `.cdt/.ceo/.dpa`, `.cnt`, `.fif`, Compumedics `.slp`, Nihon Kohden `.eeg/.21E`; read-only `SHA-256` provenance and automatic channel / event / sampling-rate inspection |
| **Interactive Manual Workbench (No LLM Needed)** | Multi-channel continuous browsing, stage comparison (`raw` / `filtered` / `clean` / `overlay`), interactive ICA triad review (topomap + activation + PSD + before/after preview), Epoch QC, side-by-side branch comparison |
| **Optional Conversational Orchestration (V3)** | Multi-turn planning with persistent constraint ledger (inherit / override / revoke), structured clarifying cards (`AskDecisionCard`), explicit human review gates, targeted minimal-cost rework, and raw-waveform privacy isolation |
| **Analysis & Statistics** | ERP (with non-trial-dropping `trimmed_mean` & `kde` robust aggregators), spectral PSD / band power / entropy, time-frequency (TFR), functional connectivity (`coherence`, `wPLI`), motor imagery, wide-table stats, and heterogeneous same-name window protection (`uniform` fail-closed vs. authorized `individualized`) |
| **Reproducible Delivery (6 Equal-Tier Channels)** | Editable Word `.docx` sign-off drafts, 300-DPI / vector `.png/.svg/.pdf` figures, `.csv` / optional SPSS `.sav` tables, clean standardized `.fif`, DL `(X, y)` tensor packs, and standalone patient-free `reproduce.py` MNE replay ZIPs |
| **Local Cohort Database & Extensibility** | Multi-batch registration, deduplication, and triage (`03 Database`), local protocols / skills / plugins, headless `eeg-harness-cli`, and version-pinned `eeg-harness-mcp` |

---

## Real-Data Desktop Walkthrough

All screenshots below are captured directly from the running **Windows desktop app** (`eeg-harness-desktop`) processing **real human EEG** from two peer-reviewed open-access datasets (zero mockups, zero synthetic noise, zero private/clinical data):

- **PhysioNet `eegmmidb` (`ODC-By 1.0`)**: `S001R04.edf` and `S001R06.edf` (64 channels, 160 Hz, motor imagery)
- **ERP CORE P3 (`CC BY 4.0`, Kappenman et al., 2021)**: 5-subject visual oddball cohort (947 valid trials, continuous/ICA/spectral/connectivity replay)

### 1. End-to-end conversation: constraints → clarifying card → ICA gate → inline results (`01 Chat`)

- **Structured constraint tracking (`V3`)**: Channel scope, plot rules, deferred exports, and sign-off requirements stay pinned in a settled summary alongside structured clarifying questions (**top-center left** above) before any pipeline runs.
- **Explicit pause inside Chat**: When `S001R06.edf` reaches `review_ica`, Chat pauses directly with **5 live 64-channel ICA topomaps** and an **Open ICA components review** action button (**center right** above).
- **Inline completed results**: On `S001R04.edf` (`10/10 steps · 3 review gates`), Chat summarizes trial retention (`97%`, `29` trials) and renders the real `ERP · Fc5.` waveform card directly beneath your request (**top right** above).
- **Cohort Q&A**: Ask directly about the built-in 5-subject ERP CORE P3 cohort for instant quantitative metrics (`8.49 µV` at `Pz`) and inline `Group ERP (±1 SEM)` curves (**bottom left** above).
- Raw waveforms never leave your machine and are never sent to language models.

### 2. Review real biological artifacts at explicit human gates (`ICA review`)

Automated pipelines never silently delete components or trials. Running `S001R06.edf` pauses at **Awaiting review** and opens the interactive **ICA review** workspace: inspect 64-channel scalp topomaps (`IC00` captures a textbook frontal eye-blink dipole with the matching sharp spike at `4.0 s`, `Suggested: IC00, IC11`), EOG correlation bars, activation traces, PSD (`dB/Hz`), and live *before vs. after* waveform previews before saving a new version.

![EEG-Harness interactive ICA human review gate on real PhysioNet S001R06.edf EEG showing frontal eye-blink dipole IC00, EOG scores, activation spike, PSD, and before/after preview](docs/assets/03-workbench-real-ica.png)

### 3. Browse multi-stage continuous human EEG (`Waveforms`)

After sign-off, browse continuous 64-channel traces (`clean_raw.fif`, `12 / 64` channels per screen with `T0` / `T2` event markers and `158 µV` calibration bar). Switch seamlessly between `Input raw`, `Filtered raw`, `Clean raw`, and `Reviewed epochs`, or toggle `Overlay versions` in focus-canvas mode. Original recordings remain SHA-256-locked and untouched.

![EEG-Harness continuous waveform browser on real PhysioNet S001R04.edf 64-channel EEG in light mode with stage comparison bar](docs/assets/02-workbench-real-waveform.png)

### 4. Spectral PSD, band power, entropy & occipital alpha topomap (`Spectrum & time-frequency`)

Switch to **Statistics → B Spectrum & time-frequency** to inspect real human subject-level spectral features (`ERP CORE P3 S01`): `FP1` power spectral density (`µV²/Hz`), five-band power comparison (`Target` vs. `NonTarget`), alpha-band scalp topography (clear posterior occipital peak), and nonlinear indices (`TBR`, permutation entropy, sample entropy).

![EEG-Harness spectral analysis view on real ERP CORE P3 S01 EEG showing FP1 PSD, band powers, occipital alpha scalp topomap, and entropy metrics](docs/assets/04-workbench-real-spectrum.png)

### 5. Functional connectivity networks (`Connectivity`)

Open **Statistics → C Connectivity** to examine real alpha-band inter-channel coherence across all 28 sensors with an interactive edge-threshold slider, condition/band/metric selectors, and one-click `PNG / PDF / SVG` export.

![EEG-Harness functional connectivity view on real ERP CORE P3 S01 EEG showing 28x28 alpha coherence matrix and threshold slider](docs/assets/05-workbench-real-connectivity.png)

### 6. Cohort ERP comparison & branch switching (`A ERP`)

Compare group-averaged P300 waveforms across the 5-subject ERP CORE P3 cohort (`Target`, `Non-target`, `Target − non-target` with `±1 between-subject SEM`), toggle between `Arithmetic mean` and robust non-trial-dropping aggregators (`trimmed_mean`, `kde`), overlay individual participant curves (`S01`–`S05`), and stage figures directly into the **Delivery Basket**.

![EEG-Harness cohort ERP view on 5-subject ERP CORE P3 dataset showing P300 difference wave, SEM bands, S01-S05 navigation, and delivery basket counter](docs/assets/06-workbench-real-erp-cohort.png)

### 7. Package verified deliverables (`Delivery & Export Center`)

Click **Delivery & Export** from any view to manage the persistent basket and export across **6 equal-tier channels**:

1. **Word sign-off form (`.docx`)** — Structured quantitative tables and checked basket figures separated from editable narrative placeholders (`DRAFT` / `SIGNED`).
2. **High-res vector figures (`.png` / `.svg` / `.pdf`)** — Publication-ready plots honoring current polarity and branch selection.
3. **Statistics tables & summary (`.csv` / optional `.sav`)** — Includes **heterogeneous same-name window protection**: inconsistent time windows across subjects fail closed by default; authorized individualized windows record exact `window_start_ms` / `window_end_ms` bounds in `long.csv`, `group.csv`, and `export_manifest.json`.
4. **Standalone MNE replay script (`reproduce.py` ZIP)** — Patient-free archive that reproduces the run and verifies checksum parity.
5. **Clean standardized EEG data (`.fif`)** — Active stage outputs with full parent lineage.
6. **DL `(X, y)` tensor pack** — Ready-to-train arrays aligned with reviewed epochs and metadata.

![EEG-Harness Delivery and Export Center showing staged basket, Word report draft preview with embedded ERP figure, and six equal-tier export tabs](docs/assets/07-delivery-real-report.png)

### Full dark & light mode parity

Switch instantly between dark and light modes, four theme presets (`paper` / `classic` / `graphite` / `sea salt`), and page zoom from the bottom-left rail — as shown in the dark-mode 64-channel monitor screenshot at the top of this page.

---

## Desktop Surfaces & Core Guarantees

The left icon rail organizes daily work into four connected surfaces plus the standalone **Delivery & Export Center**:

1. **`01 Chat`** — Real user sessions, pinned ERP CORE P3 showcase homepage, plain-language request bar (local Ollama/OpenAI-compatible models or external APIs), and V3 cross-turn constraint tracking.
2. **`02 Workbench`** — Interactive manual review across `Intake`, `ICA review`, `Epoch QC`, `Waveforms`, and `Statistics` (`ERP`, `Spectrum / TFR`, `Connectivity`, `DL tensor`, `Group audit`), with side-by-side branch comparison.
3. **`03 Database`** — Local cohort catalog for multi-batch registration, deduplication, provenance tracing, and triage queues.
4. **`04 Settings`** — Themes, page zoom, independent UI vs. report language (`en`, `zh-CN`), optional model endpoint configuration, and local plugin controls.

### Key Engineering Guarantees

- **Read-only source provenance:** `.edf`, `.bdf`, `.vhdr/.eeg/.vmrk`, `.set/.fdt`, `.cdt/.ceo/.dpa`, `.cnt`, `.fif`, Compumedics `.slp`, and Nihon Kohden `.eeg/.21E` recordings are hashed (`SHA-256`) on intake and never overwritten.
- **Methodological transparency:** Preflight checks verify reference timing before ICLabel, warn on `>= 0.5 Hz` high-pass filters paired with short (`< 500 ms`) baselines (Tanner et al., 2016; Delorme, 2023), and track trial attrition (`candidate -> submitted -> retained`).
- **Real-world hardware diversity:** Reusable `Protocol` + `Skill` rules adapt to 64-ch amplifiers with 32 active leads, portable 8/16-ch headsets lacking spherical-spline neighbors, and site-specific trigger logs.
- **Localization & regional support:** Full **English (`en`)** and **Simplified Chinese (`zh-CN`)** interface with independent `report_lang`, CJK font fallback chains for Matplotlib figures, and bidirectional text isolation groundwork.

---

## Installation

Requires **Python 3.10+** (desktop interface verified on Python 3.12 with PySide6 6.9.1).

### Desktop installation (recommended)

```sh
python -m pip install -e ".[desktop]"
eeg-harness-desktop
```

On Windows, you can also double-click `Start-EEG-Harness.bat` after installing dependencies.

Optional extras (SPSS `.sav` export, ICLabel proposals, AutoReject what-if audits, dev tests):

```sh
python -m pip install -e ".[desktop,spss,iclabel,autoreject,dev]"
```

Headless CLI (shares the same workspace and session ledger as the desktop app):

```sh
eeg-harness-cli --help
# or: python -m eeg_harness.cli --help
```

### Air-gapped / hospital intranet installation

On an internet-connected machine matching the target OS and Python version, download a local wheelhouse:

```sh
python -m pip download --dest wheelhouse ".[desktop]" "setuptools>=77" "packaging>=24.2"
```

Copy the repository checkout and `wheelhouse/` directory to the offline workstation and install without network access:

```sh
python -m pip install --no-index --find-links wheelhouse ".[desktop]"
python -m eeg_harness.desktop
```

Set `EEG_HARNESS_HOME` to control where workspaces, job ledgers, and drafted reports are stored.

---

## Quickstart & Reproducible Benchmarks

Try the end-to-end synthetic walkthrough (no dataset download required):

```sh
python demo/make_demo_data.py
python demo/run_demo.py
```

Run the automated test suite and strict translation audit locally:

```sh
python -m pytest -q
python tools/check_i18n.py --strict
```

Public benchmark scripts under `benchmarks/` validate planner determinism, read-only public dataset handling, and ERP numerical fidelity (continuous human EEG files are not redistributed; `eeg_harness/resources/erp_core_p3/` bundles only lightweight CC BY 4.0 derived ERP summaries):

```sh
# 1. Bilingual deterministic intake/planner evaluation (en & zh-CN)
python benchmarks/run_planner_eval.py --backend rules --lang both

# 2. Public BIDS / EDF / EEGLAB provenance verification (PhysioNet eegmmidb, OpenNeuro ds003061)
python -m benchmarks.verify_public --cache runs/public-cache --download --output runs/public-verification.json

# 3. ERP CORE P3 (Kappenman et al., 2021, CC BY 4.0) replay & robust aggregation audit
python -m benchmarks.erp_core_p3 trials --data-root <ERP_CORE_RAW_DIR> --epoch-root <ERP_CORE_EPOCH_DIR>
python -m benchmarks.erp_core_p3 kde-stress --data-root <ERP_CORE_RAW_DIR> --epoch-root <ERP_CORE_EPOCH_DIR>
```

Pre-computed de-identified benchmark summaries are available in [`benchmarks/results/erp_core_p3_summary.json`](benchmarks/results/erp_core_p3_summary.json).

---

## Local Extensions & MCP Control Plane

EEG-Harness discovers extension manifests in `eeg_harness/plugins/` without importing or executing untrusted code automatically:

```sh
python -m eeg_harness.plugins.synthetic_rms synthetic-rms.csv
```

Custom extensions and external MCP clients (`eeg-harness-mcp`) follow strict invariants:
1. Source recordings remain read-only; outputs are written as checksummed workspace artifacts.
2. External calls carry version-pinned `expected_refs` and a stable `idempotency_key`; stale state fails closed (`stale_input`).
3. No plugin, skill, or MCP client may fabricate, simulate, or auto-approve a human review gate.

---

## Roadmap

- **Phase 1 — EEG / ERP Local Workbench** (`v0.1.0-beta`, *current*): Offline manual workstation, V3 conversational constraint runtime, local cohort management, and 6-channel reproducible delivery.
- **Phase 2 — Long-Term Sleep & Epilepsy Reader** (*planned*): High-throughput multi-hour / high-sampling-rate browsing, montage & reference switching, manual sleep staging, and epileptiform event annotation.
- **Phase 3 — Operator, Plugin & Skill Ecosystem** (*planned*): Operator SDK, plugin compatibility & parameter contracts, external algorithm integration, and visual workflow graphs.
- **Phase 4 — Dedicated Local EEG Small Model** (*planned*): Offline-deployable domain model trained on verified workflow trajectories to handle requirement clarification, operator scheduling, and minimal-cost rework locally.

---

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for scope statements, third-party package licenses, LGPL binary-bundling notes, and public dataset citations.
