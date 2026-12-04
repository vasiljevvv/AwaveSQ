> **Снимок аудита, не текущий статус.** Отчёт отражает состояние кода на указанном ниже HEAD и содержит выводы, часть которых уже закрыта последующими изменениями. Не используйте его старые пункты как подтверждение текущего отсутствия функций. Актуальный статус проверяйте по `docs/MEASUREMENT_ACCURACY_ROADMAP.md`, последним коммитам и результатам CI. Физическая проверка оборудования остаётся отдельным обязательным этапом.

# AwaveSQ 2.0 — deep technical audit

Audit snapshot: 2026-12-04  
Reviewed branch: `foundation/architecture-skeleton`  
Reviewed code HEAD: `76998b2562dc1209546d4ec05c317a24a8c370a8`

## Executive conclusion

**The current repository is a numerical/application foundation, not a usable end-to-end car-audio measurement and tuning system. It must not be presented as ready for real system calibration.**

The mathematical core contains useful work: RBJ IIR sections, analytic biquad group delay, magnitude-domain crossover fitting, Sweep deconvolution, phase interpolation and coherent summation, constrained PEQ optimization, calibration parsing, and project persistence. However, the desktop UI does not yet connect these algorithms to real audio devices or expose the measurement workflows. The AI assistant is not yet connected to measurement arrays or tuning calculations.

CI success confirms the tested code paths, not acoustic validity or hardware operation.

## Verification actually observed

- Code verification commit `76998b2562dc1209546d4ec05c317a24a8c370a8`; subsequent commits changed the audit documentation only.
- Main CI run `47216831484`: Ubuntu and Windows jobs completed successfully.
- Ubuntu tests: **381 passed, 5 skipped**.
- Windows tests: **381 passed, 5 skipped**.
- Windows UI smoke suite: **14 passed**.
- Ruff completed successfully in all applicable jobs.
- Installer run `47216831748`: PowerShell syntax validation, PyInstaller application build, Inno Setup compilation and artifact upload all completed successfully.
- Installer artifact `AwaveSQ-Setup-2.0.0.exe`: 69,619,178 bytes; SHA-256 `b1ffe3b9dc8b8a2ec80189a9337792c95624519c6973ba0b0b721d80868f6b7e`.
- The artifact ZIP and PE header were inspected. The installer was **not** executed on a clean Windows machine.
- No physical audio interface/microphone test, no Awave A10D hardware test, no live Ollama inference test, and no live cloud-provider API test was performed.

## Critical blockers

### C-01 — No end-to-end measurement hardware path

**Evidence**
- `application/ports/audio.py` defines only a mono `record()` capture port.
- There is no playback/output port, duplex stream contract, device discovery, device capability negotiation, channel routing, callback/xrun handling, or clock-domain management.
- `application/use_cases/mmm.py` and `sweep.py` accept arrays already captured elsewhere; they do not acquire hardware data.
- `ui/main_window.py` explicitly states that audio capture, measurement analysis and DSP writes are not connected. The measurement page is a read-only metadata table.

**Impact**
The user cannot run MMM or Sweep from the application, select the USB microphone, select the playback interface, route the reference channel, verify levels, or repeat a measurement from the GUI.

**Required**
Implement a duplex audio I/O abstraction and concrete Windows backend; device enumeration and channel mapping; exclusive/shared-mode handling; callback health, underrun/overrun and clock diagnostics; calibrated input/output level checks; and complete UI workflows. Keep hardware I/O outside the numerical core.

### C-02 — Sweep impulse response is windowed at the wrong time origin

**Evidence**
- `core/sweep.py::analyze_sweep_recording` multiplies the entire extracted impulse response by `np.hanning(ir.size)`.
- The deconvolution segment deliberately starts before the sweep (up to 100 ms pre-roll).
- The direct arrival is therefore near the beginning of the IR array, not at its midpoint.
- For the default 5 s sweep plus 1 s tail, the direct impulse around the 100 ms pre-roll point receives approximately **−51 dB** Hann-window weighting (depending on exact returned length).

**Impact**
The response is not being windowed around the direct impulse. The direct response is suppressed while later reflections receive substantially more weight. This corrupts the spectral response used for magnitude, phase and group-delay calculations. A common scalar attenuation may cancel in some normalized comparisons, but the reflection weighting and absolute levels do not.

**Required**
Replace the full-length symmetric Hann with a correctly defined, impulse-centred gate/window. Gate start/end must be explicit and inspectable; provide an ungated or controlled-tail mode where appropriate. Preserve the correct time origin and verify with synthetic impulse responses at several offsets, lengths, reflection patterns and fractional delays. Do not select an arbitrary gate duration without validating the car-cabin use case.

### C-03 — Arrival-time estimate is the global impulse peak

**Evidence**
- `deconvolve_sweep` chooses `argmax(abs(impulse))` as the arrival sample.
- `AnalyzeCrossoverPair` uses the difference of these peak-derived `arrival_delay_ms` values to select the phase-cycle branch in `calculate_phase_alignment`.

**Impact**
The largest IR peak is not guaranteed to be the direct acoustic arrival. Driver/enclosure group delay, crossover phase, resonances, cabin reflections or a stronger reflection can move the peak. For subwoofer-to-midbass alignment this can select the wrong 360-degree phase cycle even when the phase at the crossover is measured correctly.

**Required**
Separate geometric/direct arrival estimation from the IR peak and from frequency-dependent group delay. Add onset/energy and correlation-based estimators with confidence and ambiguity reporting. Use a robust broadband phase-slope or cross-correlation estimate to select phase-cycle candidates, then evaluate the candidate against the actual crossover band. Do not silently equate peak time with propagation time.

### C-04 — Sweep measurements do not identify or enforce a common timing reference

**Evidence**
- `SweepAnalysis` contains timing marker positions and drift but no reference-speaker ID, reference measurement ID, routing identity, or shared-clock/reference session identifier.
- `coherent_sum_responses` and `AnalyzeCrossoverPair` accept independent analyses without checking that they were measured against the same acoustic timing reference.

**Impact**
Phase comparison and coherent summation can be performed on measurements with incompatible time origins and still return plausible numerical output.

**Required**
Persist a timing-reference identity and acquisition/routing metadata with every Sweep analysis. Reject or explicitly re-reference incompatible measurements before phase alignment or coherent summation.

### C-05 — DSP delay range does not match Awave A10D

**Evidence**
- `domain/dsp.py::DspChannelConfig` permits 0–100 ms.
- `core/channel_response.py::apply_channel_controls` and `cascade_group_delay_ms` also permit up to 100 ms.
- The intended A10D workflow has a 15 ms delay ceiling.

**Impact**
The app can accept and simulate a delay that cannot be entered into the target processor. A phase-alignment recommendation may therefore be impossible to apply.

**Required**
Introduce explicit device capability profiles. For the A10D profile enforce 0–15 ms at validation, proposal generation and export boundaries. Keep generic vendor-neutral profiles separate from A10D-specific limits. Clamp nothing silently; report infeasible solutions and alternatives.

### C-06 — DSP channel model omits crossover filters

**Evidence**
- `DspChannelConfig` models PEQ, shelves, All-Pass, delay, polarity, preamp and phase rotation, but no HPF/LPF crossover configuration.
- `CalculateDspChannelResponse` evaluates only those modeled filters.
- `BuildDspProfile` exports PEQ and optional shelves/All-Pass but not HPF/LPF.
- `AnalyzeCrossoverPair` does not accept a proposed crossover filter cascade for phase/sum prediction.

**Impact**
The calculated channel response and group delay can omit the filters that dominate phase around the crossover. A proposed acoustic crossover cannot be evaluated end-to-end as the complete DSP signal chain.

**Required**
Add typed HPF/LPF domain models and actual A10D capabilities. Evaluate the complete cascade (HPF, LPF, PEQ, shelves, All-Pass, delay, polarity and phase rotation) as one complex transfer function. Use the same chain for prediction, comparison and export.

### C-07 — AI agent cannot perform measurement-led analysis

**Evidence**
- The only registered application tool in the desktop composition is `get_project_summary`.
- That tool returns measurement metadata, profile counts and AutoEQ summary metrics, but no measurement arrays or numerical analysis results.
- No registered tools invoke MMM analysis, Sweep analysis, phase alignment, crossover fitting or AutoEQ.
- `RunAssistantTurn` deliberately performs one model turn and does not continue after tool execution.
- The conversation UI displays tool status only; tool outputs are not added to model context for a follow-up reasoning turn.
- The system prompt explicitly states that DSP diff generation and native A10D writes are not implemented.

**Impact**
The agent can discuss audio engineering in general, but it cannot inspect the user's actual measurements, calculate a diagnosis using AwaveSQ's numerical core, compare alternatives, or build a validated tuning proposal. Observer/Advisor/Executor labels do not imply capabilities that are not registered.

**Required**
Create typed, bounded, read-only tools for measurement summaries and selected numerical analyses. Feed validated tool results back to the model through a bounded tool-call loop. Advisor must produce structured, deterministic DSP diffs backed by numerical-core results, with before/after predictions and explicit evidence. Executor must remain disabled until a real A10D adapter, read-back verification and explicit confirmation flow exist.

## High-priority correctness and quality findings

### H-01 — MMM has no coherence, SNR or clipping validity gate

`core/mmm.py::analyze_mmm_recording` computes a ratio of averaged input and reference powers. It does not calculate cross-spectrum/coherence, estimate noise floor, detect clipping, or report confidence by frequency. A low-energy or noisy region can be interpolated across gaps and appear as a smooth response.

Add transfer-function estimation appropriate to the acquisition topology, coherence/noise-floor reporting, clipping and overload detection, and validity masks. Do not silently interpolate invalid bins into apparently measured data.

### H-02 — MMM's nominal 1/48-octave axis overstates low-frequency resolution

The output axis is spaced at 1/48 octave, but the default 65,536-sample FFT at 48 kHz has 0.732 Hz bin spacing. Around 20 Hz, a 1/48-octave band is only about 0.29 Hz wide. The implementation therefore falls back to the nearest FFT bin for these low-frequency bands. The displayed frequency grid is 1/48 octave, but the effective measurement resolution is not.

Increase the effective FFT length/averaging strategy for low-frequency accuracy or expose the true effective resolution and avoid implying independent 1/48-octave information where the FFT cannot resolve it.

### H-03 — Timing-marker detection has no minimum correlation/confidence threshold

`detect_timing_markers` selects the largest normalized correlation in each search window but does not require either peak to exceed a minimum confidence or peak-to-sidelobe threshold. A mathematically valid separation is not proof that the marker was detected. Return an explicit low-confidence failure rather than a successful timing result when the marker is ambiguous.

### H-04 — Phase alignment is single-frequency, not band-optimized

`AnalyzeCrossoverPair` derives a delay from phase at one crossover frequency and then previews a coherent sum over a local band. It does not optimize the delay/polarity/phase-rotation candidate against the whole weighted crossover region. Add a band objective and report residual phase and predicted summation across the full overlap band; keep the single-frequency result as a diagnostic only.

### H-05 — Crossover fitting is magnitude-domain only

`synthesize_acoustic_crossover` and `synthesize_acoustic_bandpass` fit magnitude targets. They return IIR sections but do not jointly optimize or validate the acoustic phase sum of adjacent drivers. The current pair-sum workflow does not consume those proposed sections. Magnitude fit success must not be interpreted as phase-alignment success.

### H-06 — Calibration is silently zero outside the file's range

`CalibrationCurve.correction_at` returns 0 dB outside the calibration range. This is a deliberate no-extrapolation behavior, but the caller receives no validity mask. UI and analysis should warn when requested frequencies lie outside the microphone calibration file's valid range.

### H-07 — Local-agent ready state is a marker, not a live health check

`AgentStatusWidget` trusts `agent-ready.txt` without checking that Ollama's API is running and the configured model is still installed. A stale `agent-status.json` in a downloading state can also keep the UI showing progress after the installer process has died; the `updated_at` timestamp is not checked. Add stale-state detection and a lightweight local API/model health check before showing the persistent ready icon.

### H-08 — Ollama model detection uses substring matching

The PowerShell bootstrap tests whether the output of `ollama list` contains the text `qwen3:8b`. This can match a differently named model containing that substring. Parse the model-name column and compare the exact model identifier.

## What is already sound or promising

- RBJ PEQ, HP/LP, shelves and second-order All-Pass formulas are implemented in a clean numerical module.
- Biquad stability is checked using pole locations.
- Analytic IIR group delay is compared against a numerical phase derivative in tests.
- Phase interpolation uses linear frequency, which preserves the linear phase slope of a pure delay.
- Coherent summation is complex-valued rather than magnitude-only.
- LR target construction and LR IIR sections have unit tests against ideal magnitude targets.
- AutoEQ is bounded, uses no target extrapolation, caps boost, and estimates cascade peak boost on a dense grid.
- Project archive loading validates bounded NPY payloads and disables pickle.
- AI tool registry uses allowlisting, schema validation, bounded arguments and explicit approval for mutating tools.
- Local Ollama HTTP transport is restricted to loopback, disables proxy use and redirects, and bounds request/response sizes.

These strengths do not remove the blockers above.

## Required audit and implementation sequence

1. **Measurement integrity:** define duplex acquisition contracts, device discovery/routing, levels, clock-domain behavior, callback health and repeatability. Add an end-to-end synthetic audio pipeline and later real-device acceptance tests.
2. **Sweep correctness:** fix IR window/gating; robustly detect direct arrival; enforce timing-marker confidence; persist timing-reference identity; add end-to-end synthetic tests with known delays, fractional delays, polarity, filters, reflections and clock drift.
3. **MMM correctness:** add coherence/SNR/clipping/validity masks and true low-frequency resolution; verify reference-channel topology.
4. **DSP model:** model actual A10D HPF/LPF and channel capabilities, enforce the 15 ms delay limit, and calculate the complete complex channel response.
5. **Alignment engine:** optimize delay/polarity/phase rotation/All-Pass across the actual overlap band, including sub-to-midbass cases; report ambiguity and predicted sum.
6. **AI integration:** expose measurement-backed numerical tools, implement bounded tool-result round-tripping, build Advisor diffs with evidence, and keep Executor unavailable until native A10D write/read-back safety is implemented.
7. **Acceptance testing:** real USB microphone calibration files, repeatability, acoustic reference routing, A10D capability checks, and controlled comparison against REW on identical recordings.

## Release gate

Do not mark AwaveSQ as a completed measurement/tuning system until all critical blockers are closed, synthetic regression tests pass, Windows packaging is tested by installing and launching the actual installer, and real-device validation is documented. Unit-test success alone is not a release gate for acoustic correctness.


### C-08 — Project archive silently discarded DSP controls (fixed in audit branch)

**Evidence**
- `_dsp_to_dict` serialized PEQ, shelves, All-Pass and phase rotation.
- `_dsp_from_dict` restored only PEQ, preamp, delay and polarity.
- A project save/open cycle therefore silently lost shelf filters, All-Pass filters and the phase-rotation setting.

**Impact**
A user could save a project containing phase correction and reopen it with those settings missing. This is especially serious for the intended A10D workflow.

**Correction committed**
- Project deserialization now restores `DspShelfBand`, `DspAllPassBand` and `phase_rotation_deg`.
- The archive round-trip fixture now contains all three control types so equality checks detect regressions.
- Commit: `28e449f18816959e9148ad3befacea2d1045b149` (includes the deserializer correction in its parent commit).

### H-09 — Measurement records do not preserve enough acquisition provenance

`ProjectMeasurement` currently records only ID, name, kind, sample rate, sample count and channel count. It does not bind each capture to its actual device/routing, input/output gain, microphone calibration identity and orientation, timing-reference identity, acquisition settings snapshot, or processing/gating parameters. Project-level MMM/Sweep settings can change after a measurement was made.

This prevents robust reproducibility and makes it difficult for an AI agent to distinguish measurements made under different conditions. Store an immutable acquisition/processing metadata snapshot with each measurement, including calibration-file identity/hash and timing-reference identity. Do not rely only on mutable project defaults.


### H-10 — DSP profiles accepted filters at or above Nyquist (fixed in audit branch)

`DspProfile` validated the sample rate but did not check PEQ, shelf or All-Pass center frequencies against that profile's Nyquist frequency. Invalid profiles could therefore be saved and only fail later when a response calculation attempted to design the filters.

**Correction committed:** `DspProfile` now rejects all PEQ, shelf and All-Pass frequencies at or above Nyquist; parameterized tests cover all three filter types.


### H-11 — Frozen result objects still expose mutable NumPy buffers

Several result dataclasses are declared frozen but retain writable NumPy arrays. This includes `SweepAnalysis`, `SweepSumResponse`, crossover solution values and `MmmAnalysisResult`. A caller can mutate the arrays after analysis, changing later plots/sums or invalidating the relationship between a stored result and its source.

Copy result arrays at the application/core boundary and mark them read-only, as already done by `AutoEqResult`, `CalibrationCurve` and `DspChannelResponse`. Add tests that attempted writes fail and that caller-owned input arrays cannot mutate stored results.

### H-12 — A10D phase-rotation transfer model still needs hardware characterization

`apply_channel_controls` currently models phase rotation as a frequency-independent complex multiplier `exp(j·theta)`, with no change in group delay. That is internally consistent with a pure constant phase offset, but no A10D hardware measurement or vendor response characterization has confirmed that this is the exact transfer behavior of the processor's phase-rotation control.

Before using phase rotation as an optimizer variable, compare measured A10D responses at several settings (including 0°, 90°, 180°, 270° and 360°) and verify magnitude, phase and group delay across frequency. Keep the model marked as an assumption until this acceptance test passes.

### H-13 — Ollama download percentage is not a guaranteed whole-model percentage

The bootstrap parses any percentage printed by `ollama pull` and places it directly in one progress bar. The CLI can report progress for individual layers, so the percentage may reset or describe only the currently transferred layer rather than aggregate model completion. A future implementation should use Ollama's structured pull progress and aggregate `completed/total` bytes across layers, or label the display explicitly as per-layer progress.


### C-09 — Alignment workflow cannot optimize the available All-Pass controls

**Evidence**
- `AnalyzeCrossoverPair` and `coherent_sum_responses` can preview gain, delay, polarity and constant phase rotation.
- They do not accept or search candidate `DspAllPassBand` values.
- The channel-response calculator can model All-Pass sections in isolation, but that transfer function is not composed into the crossover-pair optimization.
- Polarity and phase rotation are supplied as current values; the use case does not compare the available alternatives and rank them by overlap-band summation.

**Impact**
The application cannot yet perform a complete A10D alignment search across delay, polarity, phase rotation and All-Pass. This is a key gap for correcting complex phase mismatch when a simple delay is insufficient.

**Required**
Build a bounded candidate evaluator over the actual A10D control grid. Evaluate the full complex transfer of each driver, including crossover filters and existing PEQ/shelves/All-Pass, then search feasible delay/polarity/phase-rotation/All-Pass candidates. Rank by a documented, frequency-weighted overlap-band objective and report predicted magnitude sum, residual phase, group delay, headroom and uncertainty. Every candidate must be verified by a new acoustic measurement before being treated as achieved.


### H-14 — Coherent-sum preview accepts physically impossible delay/gain values

`coherent_sum_responses` validates that additional delay and gain are finite, but does not constrain delay to non-negative realizable values or to the selected DSP capability range. It also permits arbitrarily large finite gain values. The lower-level channel-control evaluator has tighter bounds, so the two prediction paths are inconsistent.

Add a capability-aware validation layer for all candidate and preview paths. For A10D, reject negative delay, delay above 15 ms and gain outside the supported channel range. Keep unconstrained mathematical phase-advance experiments separate from DSP-feasible recommendations.


### H-15 — Existing numerical tests do not exercise the complete acoustic measurement chain

The current Sweep tests cover stimulus shape, marker detection, drift correction, isolated deconvolution, pure-delay phase interpolation and synthetic coherent sums. They do not run a full `analyze_sweep_recording` case from generated stereo stimulus through marker detection, drift correction, deconvolution, IR windowing, frequency response, phase and group delay against a known synthetic acoustic system. The phase-pair tests use ideal pure delays; the crossover tests primarily validate magnitude targets and stable IIR sections. MMM tests validate gain recovery on random signals but not a noisy/clipped microphone capture with known transfer function, reflections, microphone correction and coherence.

Add a synthetic end-to-end acceptance suite with known ground truth: direct and fractional delays, independent clock drift, polarity, LR2/LR4/LR6 acoustic filters, PEQ, All-Pass, phase rotation, reflections, noise, clipping, low-frequency response, and repeated MMM positions. Assert both magnitude and phase errors, timing confidence, group delay, coherence/validity masks and expected coherent-sum behavior. Add golden recordings from REW with matching settings before claiming numerical parity.


### H-16 — AutoEQ does not consume measurement-validity masks

`design_auto_eq` accepts only frequency and dB arrays. It has no way to receive MMM coherence, noise-floor, clipping or Sweep timing/gating confidence masks. Consequently, it cannot distinguish a valid acoustic feature from a region where the measurement is unreliable. The conservative +3 dB per-filter boost limit reduces, but does not eliminate, the risk of fitting bad data.

Before AutoEQ, add explicit validity/confidence masks and refuse or down-weight invalid regions. Also detect narrow/deep acoustic cancellations and report them as non-correctable rather than treating them as ordinary target error.

### H-17 — AutoEQ headroom limits are inconsistent across layers

The numerical optimizer can calculate a recommended preamp below −24 dB if the combined PEQ cascade has a high peak, while `ProjectAutoEqResult` accepts only −24…0 dB. The recommendation is derived from the PEQ cascade alone and does not include existing channel gain, crossover/shelf contribution, DSP input headroom or other active processing.

Use a single explicit headroom model across optimizer, domain, project persistence and DSP capability profiles. Reject or re-optimize a result that cannot fit the actual device's gain range; never clamp the preamp recommendation and silently leave a positive peak unprotected.


### H-18 — Sweep phase and group delay have no frequency-dependent confidence mask

The Sweep path unwraps phase and differentiates it to obtain group delay, but does not suppress bins where the measured response is near the noise floor or otherwise unreliable. Numerical differentiation amplifies phase noise; those spikes can then influence phase interpolation, plots and crossover decisions. There is no per-frequency coherence/SNR/validity mask attached to `SweepAnalysis`.

Carry a validity/confidence array alongside magnitude, phase and group delay. Use a documented phase-smoothing or robust derivative method only inside valid regions, preserve raw phase for inspection, and refuse alignment calculations when the crossover band lacks adequate valid coverage.
