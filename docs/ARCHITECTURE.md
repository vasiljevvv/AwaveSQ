# AwaveSQ 2.0 — architecture

## Dependency direction

`domain` is the innermost layer. It contains immutable, unit-explicit settings and validation rules and depends only on the Python standard library.

`core` contains deterministic numerical algorithms. It may depend on NumPy and SciPy, but not on domain/application packages, UI frameworks, audio devices, storage or operating-system services. Configuration is passed through primitive parameters or core-owned protocols.

`application` coordinates use cases through typed inputs/outputs and ports. It may call domain and core APIs, but must not import UI frameworks or concrete hardware adapters.

`infrastructure` implements ports for audio devices, microphone calibration files, project storage, DSP exchange and external file formats.

`ui` is a replaceable presentation adapter. It collects user input, invokes application use cases and renders returned data. It does not own calculations or measurement state.

## Implemented numerical modules

- `core.mmm`: deterministic periodic pink-noise generation and magnitude-response analysis on a 1/48-octave frequency axis.
- `core.calibration`: validated, immutable microphone-correction curve with logarithmic interpolation and no extrapolation outside the supplied range.
- `infrastructure.calibration_files`: REW-style two-column calibration-file parser.
- `core.sweep`: stimulus generation, matched-filter timing markers, clock-drift correction, deconvolution, phase/group-delay analysis and coherent response summation. Migrated from the legacy pure module.
- `core.filters`: RBJ peaking EQ, second-order low-pass/high-pass biquads, stability validation and complex cascade response.
- `core.target_curves`: validated target data and logarithmic interpolation with extrapolation disabled by default.
- `core.autoeq`: constrained RBJ PEQ optimization with up to 31 filters, asymmetric boost/cut bounds, Q limits, log-frequency smoothing and no target extrapolation.
- `domain.dsp` / `infrastructure.dsp_json`: validated vendor-neutral DSP profile model, strict JSON type validation, versioned round-trip and atomic file replacement. This is an interchange format, not a claimed native Awave A10D file.\n- `application.use_cases.dsp_eq_copy_paste` / `infrastructure.dsp_eq_copy_paste`: channel-scoped PEQ-only export view and locale-independent tabular formatter. It validates the filter count and device frequency/gain/Q bounds, blocks rather than truncates excess filters, and keeps the AutoEQ headroom recommendation separate from the copied PEQ block. Crossovers, channel gain, phase/polarity and delay are deliberately excluded and remain manual. The tabular text is an AwaveSQ interchange format; direct-paste compatibility with Awave A10D software remains unverified.
- `domain.project` / `infrastructure.project_archive`: immutable project aggregate and versioned ZIP persistence. Includes UI-independent target-curve points. NPY headers, dtype, shape, declared metadata and exact payload length are validated before NumPy loads measurement arrays; manifest, entry count, individual arrays and total uncompressed archive size are bounded; pickle loading is disabled.
- `application.use_cases.target_curve`: converts numerical-core target curves into immutable project values and updates the project modification timestamp without introducing core dependencies into the domain.
- `domain.project.ProjectAutoEqResult` / `application.use_cases.store_autoeq_result`: stores AutoEQ filter parameters and quality metrics, links each result to its source measurement and target curve, and stores the five-column response trace (frequency, smoothed measurement, target, corrected response, residual) as a normal project measurement array.
- `application.use_cases`: typed orchestration entry points for MMM and Sweep.

## Rules

1. A calculation is migrated only with characterization tests and numerical comparison against the legacy implementation.
2. Refactoring must not silently change formulas, defaults, measurement levels or DSP parameters.
3. Units are explicit in field names and documented at API boundaries.
4. Core and domain tests must run without Qt or physical audio hardware.
5. Hardware tests are separate from CI and must be performed with real interfaces and microphones.
6. No installer is produced until the architecture, tests and Windows packaging have passed audit.
7. A module is not considered production-ready solely because its API and unit tests exist; real-device validation and regression comparisons remain separate gates.

## Current implementation boundary

The numerical foundation, application use cases, vendor-neutral DSP profiles and versioned project persistence are present. A PySide6 main desktop shell now provides project creation, archive open/save, and read-only views of measurement, DSP-profile and target-curve metadata. The UI depends on application ports for project storage and provider settings; concrete adapters are composed by the launcher. `application.project_session.ActiveProjectSession` publishes an immutable active-project snapshot to UI and future application/assistant services. The AI provider settings page can be opened from the main shell.

The PySide6 shell now has a dedicated UX specification, shared dark theme, eight primary workspaces, a collapsible contextual inspector, project actions and explicit audio/calibration/DSP readiness indicators. A reusable frequency-response plot widget renders supplied immutable trace view data on logarithmic frequency and linear level axes, preserves invalid-bin gaps, provides a coordinate cursor and supports frequency zoom; the analysis workspace accepts typed MMM application results, displays the normalized response with validity gaps, and reports segment count, response-bin resolution, coherence coverage and clipping. This is a result-display integration point only; audio acquisition and measurement controls remain unimplemented. Measurement, equalization and crossover pages communicate capability boundaries and empty states; they do not simulate device capture, filter calculations or DSP writes. The measurement table and DSP/target-curve tables remain project-backed metadata views. The UI is still a staged workstation shell, not an end-to-end measurement application. A Windows WASAPI/PortAudio infrastructure adapter now enumerates playback endpoints separately and exposes only USB microphone endpoints whose Windows PnP parent chain can be uniquely matched to USB VID/PID evidence. It probes supported sample rates, opens blocking capture/playback streams, selects microphone channels and reports input overflow/output underflow. The measurement workspace can refresh and select real USB microphones and independent playback endpoints through injected application ports. The Windows PnP adapter reads USB-parent manufacturer/product metadata; a conservative profile recognizer identifies Eversolo EM-01 only when endpoint/USB strings explicitly identify both Eversolo and EM-01. The EM-01 profile enforces mono, native 48 kHz capture; shared-mode resampling rates are not advertised as native microphone rates. The PnP adapter now reads the explicit Windows USB serial-number property rather than guessing that the final PnP path component is a serial. A persistent per-serial calibration registry supports separate 0°/90° files, SHA-256 integrity checks and no-extrapolation frequency coverage. Sweep application analysis applies magnitude-only calibration with a validity mask; phase remains untouched. The measurement UI exposes calibration assignment and MMM/Sweep format-only pre-flight checks. These checks do not open streams or establish level/synchronization readiness. A detailed USB MMM/Sweep compatibility note documents periodic pink noise, acoustic Sweep markers, clock domains, calibration orientation, resolution limits and hardware acceptance. The adapter is included in the Windows desktop dependencies and installer. However, the acquisition engine is not yet connected to MMM/Sweep, there is no shared-clock/timestamp-drift estimator, calibration selection is not yet wired to the device controls, and no physical USB hardware acceptance has been performed. Phase/impulse/group-delay plots, UI-connected AutoEQ, crossover candidate workflows and native Awave A10D read/write also remain unimplemented. Project creation/open/save is backed by the archive storage adapter; API credentials remain outside project archives.

The project archive loader validates NPY headers and exact payload lengths before array allocation, including a bounded element count. CI is configured for Linux and Windows, with a separate Windows headless Qt smoke-test job. Hardware tests remain separate from CI and require real interfaces and microphones.
