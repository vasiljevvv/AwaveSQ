# Measurement accuracy and equalization implementation roadmap

## Acceptance principle

A measurement result is not trustworthy merely because an algorithm returned an array. Every result used for equalization or phase alignment must carry enough provenance and quality information to determine where it is valid, what its resolution is, and what uncertainties remain. Invalid data must be excluded or cause a clear refusal; it must never be silently interpolated into apparently valid measurement data.

This roadmap is specific to the Awave A10D capability boundary: IIR PEQ, low/high shelves, All-Pass, delay limited to 0–15 ms, polarity inversion, and constant phase rotation in 6-degree steps. FIR is out of scope.

## Work packages and completion gates

### A. Measurement acquisition and provenance
- **Partially implemented:** Windows WASAPI/PortAudio device discovery, strict USB PnP VID/PID verification, independent playback enumeration, supported-rate probing, channel selection, blocking capture/playback streams, overflow/underflow status, application session orchestration and UI device selection.
- Remaining: stable device-change handling during an active session, callback/timestamp acquisition, common host-time correlation and clock-drift estimation, loopback/reference routing, calibration binding, level checks, safe synchronized start/stop, and connection to MMM/Sweep.
- Record device IDs, driver/backend, sample rate, channel map, input/output gains, loopback/reference route, microphone ID, calibration-file hash and orientation, timing-reference speaker ID, session ID, and acquisition settings.
- Verify actual loopback latency, clock drift, channel skew, clipping and dropped frames before accepting a capture.
- Gate: deterministic simulated-device tests plus physical USB microphone/interface acceptance tests on Windows. Do not mark hardware acquisition complete from unit tests alone.

### B. MMM accuracy
- Preserve the distinction between spatial power averaging and temporal coherence. Do not average complex transfer functions across moving-microphone positions.
- Report FFT bin spacing and effective low-frequency resolution; never claim 1/48-octave resolution where the FFT cannot resolve the band.
- Measure input/reference spectra, reference energy, local coherence where stationarity assumptions hold, clipping fraction, overload, noise-floor confidence, spatial spread and number of accepted positions/windows.
- Keep invalid bins invalid. No interpolation across low-SNR or clipped regions for EQ input.
- Gate: deterministic synthetic transfer tests with pink noise, known filters, noise, low reference level, clipping, channel mismatch, and multiple spatial positions. Verify magnitude error and validity masks.

### C. Sweep, impulse response and phase
- Validate sweep inverse/deconvolution and time-origin handling with end-to-end synthetic recordings.
- Estimate direct-arrival onset separately from impulse peak and frequency-dependent group delay.
- Add marker peak-to-sidelobe and ambiguity checks, clock-drift uncertainty, phase/SNR confidence masks, and explicit gate configuration.
- Require matching physical timing-reference and capture-session provenance before coherent sums.
- Gate: fractional delays, polarity, clock drift, reflections, noise, clipping, LR2/LR4/LR6, PEQ, shelves and All-Pass synthetic tests, then physical loopback and acoustic tests.

### D. AutoEQ
- Accept only valid, sufficiently confident measured bins; retain an explicit mask and confidence weights through resampling/smoothing.
- Do not fill deep cancellation nulls with boost. Detect narrow notches and spatially unstable regions; prefer conservative cuts and broader stable corrections.
- Optimize against the actual target and acoustic passband, with bounds for A10D PEQ count, Q, gain, frequency, shelves, existing filters and total headroom.
- Compute cascade headroom from all active filters and channel gain, not the proposed PEQ alone.
- Show predicted response and uncertainty; retain a reversible diff. A new measurement must validate any applied correction.
- Gate: synthetic known-filter recovery, robustness to noise/masked bins, null refusal, optimizer repeatability, 31-filter limit, Q/gain limits, and full cascade headroom tests.

### E. Crossover and system optimization
- Model HPF/LPF, PEQ, shelves, All-Pass, delay, polarity and phase rotation in one complex transfer chain.
- Optimize across the full overlap band, not at a single crossover frequency. Enforce 0–15 ms delay and exact 6-degree phase steps.
- Compare candidate predictions against measured acoustic sums and quantify sensitivity to uncertainty.
- Gate: synthetic LR2/LR4/LR6 and asymmetric driver responses, followed by physical A10D characterization. Phase-rotation and All-Pass behavior must be measured on hardware before being treated as calibrated models.

### F. Product integration and verification
- Keep the numerical core independent of UI and hardware libraries; connect hardware through application ports/adapters.
- Expose diagnostics and measurement validity in UI; no simulated controls or implied hardware support.
- Give AI Observer read-only measurement summaries, Advisor bounded calculation-backed diffs, and keep Executor disabled until native A10D read/write, read-back and explicit approval are implemented.
- Gate: Linux and Windows CI, architecture-boundary tests, installer smoke test, clean-machine installation, and a documented physical-hardware acceptance protocol.

## Execution order

1. Repair and stabilize current CI.
2. Build MMM quality metadata and end-to-end synthetic regression tests.
3. Propagate validity masks into AutoEQ and add conservative refusal behavior.
4. Correct Sweep arrival/phase confidence and synthetic acoustic regression.
5. Complete A10D-aware filter-chain modeling and band-based crossover optimization.
6. Implement hardware acquisition/provenance and physical acceptance tests.
7. Integrate UI/AI, run deep audit, and produce Russian user documentation.

## Definition of done

The measurement and equalization subsystem is complete only when all software gates pass on Windows and Linux, all synthetic reference cases meet documented tolerances, no invalid frequency region can silently enter AutoEQ, the UI shows quality/provenance clearly, and physical USB/audio-interface/A10D acceptance tests have been executed and recorded. If hardware is unavailable, that part remains explicitly unverified rather than being marked complete.


## Implemented progress (software; hardware validation pending)

- MMM now reports temporal coherence only where its own FFT can resolve the requested 1/48-octave bands. The application maps quality data without extrapolating below or above that range and carries an explicit coherence-validity mask.
- MMM result objects validate response masks, coherence masks, clipping fractions, segment counts and FFT-resolution metadata. Quality arrays are immutable.
- MMM bins are also invalidated when either the reference excitation or microphone signal falls below the relative energy floor; a silent microphone bin can no longer become an artificial extreme response value.
- AutoEQ smooths the measured response only. The user-defined target curve is preserved exactly during optimization and in the result.
- AutoEQ detects deep, narrow dips relative to a broader local response envelope and excludes those bins from the fitting objective. The measurement remains valid and visible; positive filter centres near detected nulls receive an explicit optimization penalty; after optimization, any positive-gain filter still centred within the null exclusion halo is removed rather than applied.
- AutoEQ returns an explicit cancellation mask separately from the measurement-validity mask. Broad response dips are not classified as narrow cancellations by this detector.
- These changes are covered by deterministic synthetic tests. CI for the newest revision is pending; physical microphone, interface and A10D validation is still required.


## USB-only measurement input constraint

- Measurement input is restricted to positively identified USB measurement microphones.
- Built-in laptop microphones, analog microphone inputs, XLR/phantom-powered microphones and external analog microphone preamplifiers are not supported measurement sources.
- Playback is a separate endpoint connected to the DSP; it may be a computer audio output and is not required to be USB.
- The application port contract now separates USB microphone capture from playback enumeration and streaming. Device descriptors carry stable identity and real advertised capabilities; unsupported sample rates/channels must be rejected rather than silently converted.
- Infrastructure must prove USB transport from operating-system/device metadata before exposing an endpoint as a supported USB microphone. A generic PortAudio name or input-channel count is insufficient.
- Software port-contract tests do not establish physical USB device support. Windows USB plug/unplug, clock drift, stream-overrun, playback-underrun and acoustic acceptance remain pending.


### Windows USB audio adapter progress (hardware validation pending)

- Implemented `infrastructure.windows_audio.WindowsAudioBackend` using the optional `sounddevice`/PortAudio desktop dependency.
- The backend uses Windows AudioEndpoint PnP enumeration and walks parent links. A microphone is listed only when a unique WASAPI input endpoint name maps to a PnP endpoint with a USB VID/PID ancestor. Unknown, non-USB and ambiguous matches are omitted.
- MME/DirectSound duplicate endpoints are excluded; only Windows WASAPI endpoints are used.
- Input and playback devices are enumerated independently. Standard rates are actively checked with PortAudio; the backend does not silently resample.
- Capture selects the requested USB microphone channel and reports PortAudio input overflow. Playback validates interleaved float32 frames and reports output underflow.
- The measurement page now has separate USB microphone and DSP playback selectors plus explicit refresh and discovery status. Selecting devices does not start streams.
- Windows installer collection includes the sounddevice package and its PortAudio runtime.
- Current software tests use fake PortAudio/PnP providers. They validate filtering, rate probing, channel extraction, short reads, overflow/underflow and error handling. These tests do not prove that the Windows PnP mapping matches every USB microphone model. Physical testing with UMIK-1/EM-01 or equivalent USB measurement microphones remains required.


### USB microphone / EM-01 compatibility progress

- Added a conservative Eversolo EM-01 profile based on Windows USB-parent manufacturer/product strings and endpoint name. The official published specification does not publish VID/PID, so the software does not invent or hard-code a USB identifier. Generic USB descriptors remain unidentified rather than being misclassified.
- The detected EM-01 profile is fixed to mono and native 48 kHz. The Windows adapter filters PortAudio-probed modes to 48 kHz for this profile, avoiding false native-rate claims caused by WASAPI shared-mode resampling.
- Added pre-flight MMM and Sweep compatibility reports: sample-rate/channel checks, stereo playback requirement for Sweep markers, EM-01 response-band checks, and explicit warnings when the individual calibration file is not loaded.
- Added `docs/USB_MMM_SWEEP_COMPATIBILITY.md` describing the current periodic pink-noise implementation, seamless-loop requirements, sample-peak dBFS semantics, MMM FFT resolution and overlap caveats, acoustic timing-marker routing, EM-01 frequency band and phase-calibration limitations.
- Added fake-backend tests for Eversolo model detection, unknown-device fallback, mono 48 kHz restrictions, MMM/Sweep rate compatibility, stereo Sweep routing and calibration warnings.
- Remaining: wire the validators and device profile into the actual measurement session UI; bind the user's individual 0°/90° calibration files to the USB serial/model identity; implement synchronized playback/capture, level checks, and independent-clock handling; then perform physical tests with the user's EM-01. CI is pending for the latest commit.


### Per-device calibration and pre-flight implementation

- Windows PnP now prefers the explicit USB serial-number property. A conservative fallback accepts only serial-shaped instance suffixes and rejects Windows location-generated suffixes containing ampersands.
- Calibration registry persists separate 0°/90° assignments keyed by model or USB VID/PID, verified serial, and orientation. It hashes the file and rejects changed/missing files. No cross-unit calibration reuse by model name.
- The measurement UI exposes calibration assignment, orientation selection, frequency-range coverage and a format-only MMM/Sweep pre-flight check.
- Unknown USB models can be assigned a calibration by explicit VID/PID + serial; the app warns that the model specification is unverified.
- Sweep analysis now applies the microphone's magnitude correction only, masks frequencies outside the calibration file and preserves phase unchanged. MMM already accepts a calibration curve at its application boundary.
- The measurement-session opening use case now enforces the EM-01 native mono 48 kHz profile even if the host driver advertises resampled modes.
- Still pending: automatically pass the resolved calibration into the actual MMM/Sweep acquisition/analysis workflow; acquire with independent input/output clocks; implement safe level checks and overrun/underrun handling; validate the real EM-01 PnP metadata and physical calibration files. Format pre-flight does not mean acquisition-ready.


## Periodic acquisition integration — 2026-12-04

The first end-to-end application orchestration slice is implemented in
`application/use_cases/periodic_acquisition.py`. It operates on a validated
`MeasurementAudioSession` (USB microphone ADC and independent playback DAC),
preserves one pre-roll capture block, primes periodic output before starting
playback, and replenishes the DAC queue while consuming timestamped ADC blocks.

Acceptance rules:
- exact requested capture sample count; pre-roll is stored separately;
- exact periodic sample repetition and explicit output-channel routing;
- reject ADC overflow, DAC underflow, queue loss, malformed callback blocks,
  and lost timing observations;
- retain separate ADC and DAC clock estimates and report their comparison only
  when both independent fits meet validity gates.

Known limits remain: no common ADC/DAC time origin, absolute latency calibration,
sample-rate conversion, or drift correction. The orchestration tests use fake
streams; physical USB microphone and DSP validation is still required. The
Windows installer CI artifact predates this integration commit and must be
rebuilt from the latest head before distribution.


## DAC end-of-stimulus and timeline integrity — 2026-12-04

- Added an explicit playback `finish()` signal. The output callback distinguishes intentional zero-fill after the finite stimulus has drained from a genuine queue starvation underrun. Hardware-reported PortAudio output-underflow flags remain failures even after finish.
- The periodic acquisition marks the finite stimulus complete only after every requested sample has been queued. A partial final block is therefore allowed to end cleanly without being mislabeled as a DAC underrun.
- Acquisition now verifies contiguous ADC and DAC frame indices. A missing capture callback or DAC timing observation is rejected instead of allowing a discontinuous timeline into MMM/Sweep.
- Added tests for clean intentional DAC silence after end-of-stimulus and ADC frame-index discontinuity rejection.
- The change still does not wait for or prove acoustic energy to have decayed in the cabin; a measured post-roll/tail phase is required before Sweep analysis can be considered end-to-end.


## Relative ADC/DAC sample timeline estimate — 2026-12-04

- Added an independent sample-timeline estimator that translates each stream's first-sample PortAudio timestamp into the host monotonic domain using the same callback's `currentTime` and monotonic callback-entry timestamp.
- The ADC and DAC frame counters are fitted independently. The estimator reports each stream's inferred frame-zero monotonic time, measured rate, residual RMS and extrapolated origin uncertainty.
- The alignment result estimates the DAC frame position corresponding to ADC frame zero and exposes an uncertainty in DAC samples. It is marked valid only when both stream fits pass their observation/span/residual gates and combined origin uncertainty is at most two samples.
- This is a software estimate from callback timing, not a hardware loopback calibration. It must be validated on the target USB microphone, WASAPI mode and playback endpoint before enabling phase-sensitive Sweep processing. A failed/uncertain alignment must remain diagnostic and must not be silently promoted to a valid timing reference.


- Follow-up precision correction: ADC and DAC `callback_monotonic_ns` are now sampled at the very beginning of each PortAudio callback, before array conversion/copying or output rendering. This minimizes software-processing delay between the PortAudio `currentTime` observation and the host monotonic timestamp used by the cross-stream timeline estimator.


## MMM reference reconstruction on the measured ADC timeline — 2026-12-04

- Added periodic-reference reconstruction using the estimated DAC frame position at ADC frame zero and the measured playback/capture rate ratio. Fractional sample positions are interpolated periodically across the loop boundary.
- The acquisition result now retains the first ADC frame index of the measured section, so the generated reference begins at the correct absolute capture frame rather than assuming that the first analyzed sample is frame zero.
- Added AnalyzeAcquiredMmm: it accepts the USB acquisition result and the exact MmmStimulus, rejects overflow/underflow, sample-rate mismatch, duration mismatch and invalid clock alignment, reconstructs the output reference on the ADC timeline, and then invokes the existing pure MMM analysis.
- The timeline model now also estimates relative sample-rate uncertainty. Reference reconstruction accumulates that uncertainty across the entire capture interval and rejects the run if the bound exceeds two DAC samples. This prevents a good start-time estimate from hiding an inaccurate long-duration drift fit.
- The reconstructed reference is immutable and retained with the MMM result. This is a software alignment path; it still requires validation against actual USB ADC/DAC hardware before treating the resulting response as acoustically certified.

- Acquired MMM now rejects any clipped ADC or output-reference samples instead of returning a numerically plausible but invalid response. Temporal coherence remains a diagnostic and is not used as a blind rejection criterion for spatial MMM.

- Periodic acquisition now stores the selected USB microphone/output device IDs, input/output channel routing, period length and SHA-256 of the exact float32 stimulus samples queued to playback. Acquired MMM verifies this digest before reconstructing the reference, preventing analysis with a different period than the one actually played.

- Periodic-reference interpolation was upgraded from linear interpolation to a 64-tap Kaiser-windowed sinc kernel, chunked to bound memory use. For DAC-to-ADC downsampling, the reconstruction cutoff is reduced to the ADC Nyquist limit. A near-Nyquist synthetic tone regression checks fractional-delay fidelity.

- Periodic acquisition now requires DAC callback frame coverage to reach the complete requested stimulus length. A capture is rejected if the timing stream does not account for every scheduled stimulus frame. This proves callback timeline coverage, not that the final acoustic energy has decayed; a later explicit post-roll/tail acquisition is still required for Sweep.

- The pre-roll block is now included in the ADC clock fit while remaining excluded from the analyzed acoustic response. This anchors the ADC timeline closer to the capture stream's frame-zero origin and improves the extrapolated ADC/DAC offset estimate.


## Finite Sweep acquisition integration — 2026-12-04

- Added `RunSweepAcquisition` for the actual finite stereo Sweep stimulus. It requires a stereo playback endpoint, routes the sweep and right-channel timing markers independently to output channels 0 and 1, primes the DAC queue before starting, and replenishes it while consuming timestamped USB microphone ADC blocks.
- The first ADC block is retained as pre-roll and excluded from the analysis recording. The complete Sweep buffer (including the designed marker guards and stimulus tail) is queued exactly once; an additional configurable acoustic post-roll is captured after the finite buffer.
- The use case rejects ADC overflow, frame-index discontinuity, non-monotonic ADC timestamps, DAC underflow, DAC frame discontinuity, callback queue loss, and incomplete DAC timing coverage. It preserves device identities, channel routing, exact stereo stimulus SHA-256, ADC/DAC clock diagnostics, stimulus length and post-roll length.
- Added `AnalyzeAcquiredSweep`, which verifies the exact played-stimulus digest, sample rate, frame count and post-roll before invoking marker-based clock correction, deconvolution, IR gating, magnitude/phase confidence and optional microphone magnitude calibration.
- Synthetic application tests cover stereo channel routing, complete finite playback, extra post-roll, mono-output refusal, ADC-overflow refusal and rejection of a substituted stimulus.
- Important distinction: host ADC/DAC callback timestamps remain diagnostics. Sweep's two acoustic markers are still the authority for acoustic sample-rate correction and relative time origin. The test suite does not establish physical speaker routing, DSP marker audibility, acoustic decay or absolute microphone-to-output latency.


## Ambient-noise capture preflight — 2026-12-04

- Added `CaptureAmbientNoise` to acquire a fixed-duration baseline directly from the selected USB microphone ADC without starting playback.
- The capture is tied to microphone device ID, input channel, sample rate, analog gain, calibration-file SHA-256 and microphone orientation. Background/active comparisons already reject any mismatch in these settings.
- The use case enforces fixed callback block size, contiguous ADC frame indices, increasing ADC timestamps, no callback loss and no clipped samples. The result is immutable and records exact sample count, actual duration, block count and clipping fraction.
- This provides the acquisition primitive for the GDProjects-style background-noise margin check (30–40 dB above ambient noise across the working band). The baseline capture and margin analysis are implemented as application services; the interactive UI sequence and automatic gating of each MMM/Sweep run are still pending.

- Acquired MMM can now accept a previously captured `NoiseCaptureResult`. It reconstructs active-capture provenance (USB microphone instance, channel, sample rate, analog gain, calibration-file SHA-256 and orientation), compares it against the baseline, and gates the MMM result on the configured bandwise noise margin (default 30 dB). The noise analysis uses the same segment/hop lengths as the selected MMM settings. If no baseline is supplied, the result explicitly has no noise-preflight result; it is not silently marked as passed.

## Persisted acquisition provenance

Every live MMM/Sweep capture is attached to the active project and stored in the .awavesq archive with its immutable numeric array. Measurement records retain the capture timestamp, USB microphone and playback endpoint IDs, selected input/output channel where applicable, calibration-file SHA-256, microphone orientation, known analog gain (or null when unavailable), peak/RMS/headroom, clipped and near-clipping sample counts, callback block count, first ADC frame index and stimulus SHA-256. Sweep source records additionally retain timing-reference and timing-session IDs. The Sweep impulse response retains the source device, level and stimulus provenance, but does not claim to be an independent timing-reference acquisition.

The archive manifest remains backward-compatible with older version-1 records: newly added provenance fields have conservative defaults when absent. Missing provenance is represented as unknown, never inferred from the device label.



## Persisted analysis datasets and archive restoration

- Every successful MMM analysis is stored as a derived response record linked to its exact raw MMM source. The numeric array retains frequency, raw and normalized response, response-validity mask, temporal coherence, coherence-validity mask and resolution confidence.
- Every successful Sweep analysis is stored as a derived response record linked to its exact raw Sweep source. The array retains frequency, magnitude, phase, group delay, magnitude-validity, phase-validity and group-delay-validity masks. The impulse response is stored as a separate linked two-column time/amplitude dataset, preserving its exact time axis rather than assuming a zero-origin sample grid. The source Sweep record continues to retain timing-reference and session identity.
- Diagnostic scalars and analysis settings (averaging count, clipping fractions, FFT resolution, normalization band, arrival delay, clock drift, onset confidence and timing identity) are serialized as validated JSON metadata in the project manifest. Non-finite numeric bins are stored as zero only alongside explicit validity masks; they are never reinterpreted as valid measurements.
- Archive loading validates analysis-source references and sample-rate consistency. The Analysis workspace reconstructs magnitude traces and diagnostic summaries from the persisted arrays after reopening a project; no acoustic analysis is silently recomputed during restore.
- Regression tests cover derived-array save/load, metadata/source linkage and rejection of orphan analysis records.


## Measurement preparation UI integration status — 2026-12-04

The earlier note above that the interactive acoustic-preflight sequence was still pending is superseded by the current implementation:

- The desktop measurement-preparation panel exposes separate MMM and Sweep preparation paths. Each mode has its own instructions and explicit operator confirmation; switching modes resets the confirmation so a Sweep fixed-microphone acknowledgement cannot be reused for a moving-microphone MMM run, or vice versa.
- The common preparation path validates USB microphone selection, calibration assignment, routing and measurement format. Ambient-noise capture and the active acoustic probe are run through the selected USB microphone and playback endpoint before the measurement path is considered ready.
- The preflight task owns the audio stream for its full duration. Relevant controls are locked while it runs, and the window cannot close while the stream is owned by the task.
- Capture level monitoring is active during MMM and Sweep acquisition. Full-scale clipping aborts the acquisition; clipping in pre-roll rejects it before the stimulus begins. The application does not silently alter OS volume, DSP gain or microphone analog gain.
- This is software integration and synthetic/fake-backend coverage only. No physical Eversolo EM-01 + Awave A10D validation has been completed. Operator confirmation of physical speaker routing and audible probe remains necessary.

Remaining measurement limitations include the absence of a verified absolute ADC-to-DAC latency map, no automatic correction for independent hardware clock drift during a running capture, and incomplete physical validation across microphone, USB controller, operating system and DSP combinations. Persisted Sweep phase and impulse-response arrays are available for later inspection, but the current analysis workspace still plots magnitude only.


## Phase and impulse-response analysis plots

- The Analysis workspace presents Sweep magnitude, wrapped phase (degrees, ±180°) and the measured impulse response in separate tabs. Magnitude retains its logarithmic frequency / dB presentation; phase uses a separate degree axis; the impulse response uses its stored time axis in milliseconds and amplitude on a linear axis.
- Invalid phase samples remain gaps; the plot does not interpolate, unwrap, smooth or synthesize missing phase values. The displayed phase is the wrapped phase supplied by Sweep analysis.
- The impulse-response plot uses the persisted time/amplitude samples directly and scales its axes to the available data. Reopening a project restores phase and impulse plots from the derived datasets, independently of the raw Sweep recording.
- These are presentation features only. They do not establish an absolute acoustic time reference or validate the microphone / ADC / DAC hardware path. Phase-sensitive alignment still requires matching timing-reference and measurement-session identities, and physical validation remains outstanding.


### Sweep group-delay validity and presentation

- `SweepAnalysis` now carries a dedicated immutable group-delay validity mask.
- The mask excludes DC and non-finite frequency/derivative values. When phase validity is available, a group-delay sample is valid only when the phase samples required by its numerical derivative stencil are all valid.
- Explicit masks are intersected with phase-derivative support; they cannot re-authorize bins whose phase data are invalid.
- The mask is persisted with the Sweep analysis. Project restoration revalidates stored masks against the phase-validity stencil so older archives with finite-only masks do not expose unreliable group-delay regions.
- The Analysis workspace now includes a group-delay graph. The phase graph preserves the numerical core's unwrapped phase and fits its vertical range to valid samples; it does not wrap or re-unwrap phase in the presentation layer.
- Automated regression tests cover derivative-stencil masking, DC exclusion, immutable masks, explicit-mask intersection, and legacy archive revalidation.
- CI for the current branch head is pending. These changes have not yet been validated against a physical acoustic measurement.


### Coherent Sweep summation validity gate

- Coherent summation now checks both the magnitude-validity and phase-validity masks for every interpolation interval on the common frequency grid.
- A frequency region cannot enter a complex sum merely because its magnitude and phase arrays contain finite placeholder values. If either endpoint supporting interpolation is marked invalid, the sum is rejected with a component-specific diagnostic.
- Legacy analyses with no magnitude mask retain their previous behavior; newly measured analyses carry and enforce the explicit mask.
- Regression tests cover invalid-band rejection and a fully valid magnitude mask. CI is pending; this software check does not replace physical validation.


### Sweep phase unwrap across low-SNR regions

- Sweep phase is now unwrapped independently within each contiguous region accepted by the phase-validity mask.
- Invalid low-SNR bins no longer participate in selecting the 2π branch for later valid frequencies. This prevents arbitrary phase in a noise-dominated gap from shifting otherwise valid high-frequency phase.
- Group-delay validity continues to require a complete valid derivative stencil, so bins adjacent to a masked gap remain excluded.
- Regression tests cover branch reset after a masked region, strict boolean masks and immutable output. Hardware/physical validation remains pending.


### Sweep response validity production

- End-to-end Sweep analysis now populates an explicit magnitude-validity mask from the measured pre-arrival noise spectrum, using a conservative 6× noise-amplitude threshold with a numerical floor.
- Phase validity uses the same response-SNR threshold, then phase is unwrapped independently within each contiguous valid region. The magnitude mask is no longer absent by default for newly acquired Sweep data.
- The masks are persisted by the existing analysis dataset path and consumed by coherent summation; invalid response regions are not silently treated as valid merely because their stored dB values are finite.
- Synthetic end-to-end coverage now asserts that acquisition emits correctly shaped boolean magnitude and phase masks with valid bins. This remains a software regression check, not a physical SNR calibration.


- Phase lookup for crossover alignment now also checks the magnitude-validity mask at both interpolation support bins. A manually supplied phase-valid flag cannot override an invalid/low-SNR response magnitude.


### A10D phase-alignment feasibility

- The crossover-pair application workflow now checks the signed relative delay recommendation against the Awave A10D 15 ms per-channel delay capability before predicting or presenting an alignment.
- If the required relative delay exceeds the processor's achievable 0…15 ms channel-delay difference, the workflow refuses the recommendation with the required and available values instead of returning an unimplementable setting.
- Regression coverage includes a synthetic 16 ms relative-arrival case. This validates the software capability gate; it does not characterize real A10D delay behavior.


### Weak direct-wave detection before stronger reflections — 2026-12-04

- Reduced the relative onset threshold from 5% to 1% of the strongest event in the bounded arrival-search window. This allows a first direct wave substantially weaker than a later reflection to be detected; at the 6 dB onset-confidence boundary, the direct wave can be about 34 dB below the strongest event. Actual detection remains limited by the measured pre-arrival noise bound.
- The robust pre-arrival 8-MAD noise threshold remains authoritative whenever it is higher than the relative floor; the threshold fraction is still passed through the inverse-kernel onset-bias calibration.
- Added a synthetic regression with a direct impulse 28 dB below a later reflection. This is a software regression only; acoustic onset performance still needs validation in a vehicle cabin with the USB microphone and timing-reference speaker.

### Sweep onset confidence boundary regression — 2026-12-04

- Corrected the onset-estimator docstring to match the implemented 1% relative threshold and 8-MAD pre-arrival noise gate.
- Added a pair of deterministic tests at the 6 dB acceptance boundary: a direct wave 34 dB below the strongest reflection is accepted, while a 35 dB weaker direct wave is rejected.
- These tests characterize the software confidence rule in a quiet synthetic recording. They do not establish an acoustic detection limit in a vehicle cabin; the actual limit depends on the pre-arrival noise estimate and inverse-sweep kernel.

### Complex Sweep transfer regression — 2026-12-04

- Added a deterministic synthetic regression that convolves a generated logarithmic Sweep with a known impulse response containing a 32.35-sample fractional direct delay and a later reflection.
- The test deconvolves the recording and compares the recovered complex transfer function with the known system transfer over a reliable mid-band, allowing one fitted complex scalar to isolate transfer-shape error from overall calibration gain.
- Acceptance limits: direct-peak timing within 0.3 sample and relative complex-transfer error below 8% over 500 Hz–12 kHz where the reference response is sufficiently strong.
- This is a software regression only. Independent ADC/DAC clock drift and physical USB timing remain separate validation items.

### Clock-drift phase preservation regression — 2026-12-04

- Added a synthetic 1,000 ppm independent-clock mismatch test using three simultaneous tones at 317 Hz, 1,003 Hz and 7,913 Hz with non-zero starting phases.
- The recorded waveform is generated on the faster ADC timebase, corrected using the two-marker expected/observed sample separation, and compared against the original output-clock waveform away from resampling edge transients.
- Acceptance criterion: multi-tone RMS waveform error below 0.015 after resampling. This exercises both frequency and phase continuity rather than checking corrected sample count alone.
- Still not covered: marker timing uncertainty, non-linear clock wander during a take, sample slips, and physical WASAPI/USB clock behavior.
