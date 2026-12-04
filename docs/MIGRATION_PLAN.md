> **Исторический документ миграции.** Этот план фиксирует этапы переноса со старого репозитория и содержит статусные записи, сделанные на ранних этапах разработки. Они не являются актуальным описанием возможностей текущей ветки. Для текущих функций и незакрытых рисков используйте README.md и docs/MEASUREMENT_ACCURACY_ROADMAP.md.

# Migration plan

## Sequence

1. Establish package layout, dependency rules, CI and domain contracts.
2. Inventory legacy modules and their public APIs.
3. Add characterization fixtures for existing outputs and edge cases.
4. Migrate one numerical subsystem at a time: MMM, Sweep, filters/calibration, target curves, crossover/phase, AutoEQ.
5. Implement infrastructure adapters for audio, microphone calibration, project storage and DSP export.
6. Add application use cases over stable domain/core APIs.
7. Build the new UI as a replaceable adapter.
8. Run numerical, integration, Windows and hardware audits before packaging.

## Acceptance gate for each migrated algorithm

- Existing implementation and tests are inspected at a pinned legacy commit.
- Inputs, units, defaults, validation and output semantics are documented.
- Deterministic fixtures cover nominal, boundary and invalid inputs.
- New and legacy implementations receive identical inputs.
- Numerical deltas are reported with explicit tolerances; unexplained differences block migration.
- No UI, device or filesystem dependency enters the numerical core.

## Legacy source

The legacy repository `vasiljevvv/Awave_SQ` is read-only for this migration. Its history and existing pull requests must not be rewritten.


## Current migration progress — MMM core

Migrated from legacy commit `fc2cb15a9acb2e4042d4faf5aeba28998ffe6782`:

- `CalibrationCurve` numerical correction model (file parsing intentionally not included).
- MMM periodic pink-noise generation.
- MMM power-spectrum ratio analysis and 1/48-octave frequency axis.
- Speaker-specific normalization reference-band selection.

Added characterization tests for peak level, known gain recovery, frequency spacing, subwoofer normalization, invalid inputs and segment averaging. The hardware capture adapter and calibration-file parser remain unmigrated. Numerical equivalence still requires an executed test run; no successful CI result has been observed yet.


## Expanded implementation status

### Implemented and CI-verified on Ubuntu/Windows (Python 3.12)
- MMM numerical core and microphone calibration model.
- Sweep stimulus, marker timing, clock-drift correction, deconvolution, phase and coherent summation.
- RBJ biquad design and response evaluation.
- Target-curve interpolation.
- Constrained AutoEQ optimizer with a maximum of 31 PEQ sections, boost/cut/Q limits, log-frequency smoothing, filter-spacing regularization and preamp headroom calculation.
- Typed application use cases for MMM, Sweep and AutoEQ.

The last completed cross-platform run (commit `eba8e1e89c62295bfd6d4aa262cea4e23e38ca4a`) passed lint and 66 tests.

### Added after that run; verification pending
- Vendor-neutral DSP profile model.
- AutoEQ-to-profile conversion.
- Versioned JSON read/write with atomic file replacement.
- DSP profile validation and round-trip tests.

This interchange document is not a native Awave A10D preset. A vendor-specific adapter must be based on the actual device format and validated before claiming direct import compatibility.

## Project persistence implementation

Initial versioned project storage is now present on the new architecture branch:

- Immutable project aggregate with UUID identity, timezone-aware timestamps, typed MMM/Sweep/AutoEQ settings, measurement descriptors, DSP profiles and persistent target-curve points.
- Application use case converts core TargetCurve values into domain-owned immutable target-curve records without coupling the domain to NumPy.
- AutoEQ result persistence links optimizer metrics and PEQ values to the exact source measurement and target-curve IDs; five numeric response traces are stored in the project's measurement array store.
- `.awavesq` archive with a versioned JSON manifest and separate NumPy `.npy` payloads.
- Numeric arrays are stored without pickle and validated for dtype, dimensions, finite values and declared sample/channel counts.
- Archive loading rejects unsupported versions, duplicate or unsafe paths, unexpected entries and oversized uncompressed archives.
- NPY headers are inspected before NumPy allocation; dtype, dimensionality, metadata shape, element-count ceiling and exact payload length are checked first. Pickle loading is disabled.
- Project timestamps must include a timezone and modification time cannot precede creation time.
- Saves use a temporary file in the destination directory and replace the destination only after a complete archive is written.
- Application save/load use cases depend on a storage protocol; the ZIP implementation is an infrastructure adapter.

This is an initial persistence contract, not yet a final project format. Schema migration between future versions, representative large real-world datasets, crash recovery, backup behavior and compatibility tests remain to be designed and audited. Malformed NPY header and truncated-payload regression tests have been added. CI for this implementation is pending; no run has been observed for the current branch head.

## Next implementation sequence

1. Re-run CI for the DSP profile additions and fix any platform-specific issues.
2. Extend and audit project persistence with schema migration, recovery/backup behavior and representative large measurement datasets; run the new malformed-archive tests in cross-platform CI.
3. Improve audio-device discovery and define a synchronized playback/capture port before implementing a concrete USB audio adapter.
4. Implement measurement-session orchestration, calibration workflows and acquisition diagnostics.
5. Integrate AutoEQ and crossover/phase alignment into saved projects.
6. Implement a vendor-specific Awave A10D export adapter only after its file format is verified.
7. Build the UI against the stable application API; then perform Windows packaging and the full audit.


## Project archive streaming update

The project writer now streams each NPY array directly into its ZIP member instead of first building a full in-memory BytesIO copy. This reduces peak memory pressure during save for large measurement arrays while retaining float64 normalization, finite-value and shape validation, the per-array value ceiling, the total uncompressed archive limit and temporary-file atomic replacement. Cross-platform CI verification for this change is pending.


## Project archive streaming read update

Project loading now opens each NPY member as a seekable ZIP stream, validates its header and declared uncompressed size before allocating the numeric array, then lets NumPy read from that stream. It no longer calls ZipFile.read() to materialize a second full copy of each measurement array. The existing byte-based private loader path remains available for focused malformed-payload tests. Peak memory still includes the final in-memory NumPy arrays because the current public load API returns all measurements as a dictionary; a lazy/chunked project API is a separate future design decision. Cross-platform CI verification is pending.


## Archive corruption coverage

The archive test suite now covers two distinct failure modes: an intact ZIP container whose NPY member is shorter than its declared measurement shape, and a physically truncated ZIP container. The first must fail during NPY header/payload validation before NumPy array allocation; the second must be surfaced as a project-load error. These tests complement duplicate-entry, unsafe-path, oversized-manifest, unsupported-version, invalid-dtype/shape and failed-atomic-save coverage. The new tests are awaiting cross-platform CI.


## Save durability

After the ZIP writer closes the temporary archive, the save path now flushes and calls fsync on the completed temporary file before atomically replacing the destination. This improves durability against process/system interruption after a reported successful write; it does not replace filesystem guarantees for directory metadata or provide a historical backup copy. The change is awaiting cross-platform CI.

The durability path also has a failure-injection test: when fsync raises an I/O error, the previous destination remains byte-for-byte unchanged and the temporary archive is removed. This test is awaiting CI.


## Engineering audit — 2026-12-03

A focused robustness audit added the following checks:

- Project archive loading now normalizes additional malformed-container failures from unsupported compression methods, malformed ZIP structures and DEFLATE decoding into the documented project-load error.
- Regression coverage now corrupts a compressed NPY member while preserving the ZIP directory, complementing tests for truncated NPY payloads and truncated ZIP containers.
- Coherent Sweep summation no longer coerces arbitrary truthy values (for example, the string `"false"`) into polarity inversion. Polarity must be boolean.
- Sweep summation rejects non-integer grid sizes and adjustment dictionaries containing IDs that are not present in the supplied measurement set. These checks prevent silent application mistakes.
- New negative tests cover these input-validation cases.

The audit is continuing. Remaining validation gates include a complete numerical comparison against pinned legacy fixtures, real interface/microphone timing validation, stress testing with representative long recordings, and a review of project format evolution and crash-recovery requirements. A passing unit-test workflow does not replace these gates.


## Deep numerical audit — Sweep and filter/AutoEQ paths

Additional review on 2026-12-03 identified and addressed several silent-input hazards:

- Sweep recording entry points previously flattened arbitrary arrays. A two-channel capture could therefore be interleaved into a false mono signal. Processing now accepts a mono vector or an N×1 capture and rejects multi-channel arrays explicitly.
- Sample-rate and sample-index parameters no longer silently truncate fractional values or accept booleans as integers.
- Sweep phase interpolation and coherent summation now validate matching one-dimensional frequency/magnitude/phase shapes; phase interpolation rejects duplicate bins and non-finite data instead of silently sorting malformed input.
- Filter design and response evaluation now reject booleans/text/non-finite numeric inputs instead of relying on permissive Python/NumPy coercion.
- AutoEQ headroom estimation now evaluates the full cascade on a dense 65,536-point logarithmic grid and explicitly includes each filter center. This reduces the risk that a narrow peak between optimizer grid points is missed when calculating recommended preamp attenuation.

New regression tests were added for stereo flattening, mono-column captures, fractional sample rates/indices, malformed Sweep vector shapes, duplicate phase bins, invalid filter inputs and dense-grid AutoEQ headroom.

**Verification status:** the latest fully completed CI run (run 200) passed both Windows and Ubuntu, but it predates these additional deep-audit commits. The GitHub Actions run lookup has not yet returned a run for the current head; the new changes must not be described as CI-verified until a fresh run completes. The next verification pass must also include legacy numerical fixtures and measured hardware loopback data; synthetic unit tests alone cannot establish acoustic timing accuracy.


### MMM audit extension

- Fixed an ignored `duration_seconds` argument in the periodic pink-noise generator. The generated sample count is now derived from the requested duration and sample rate, with explicit duration/sample-count limits.
- MMM recording analysis now rejects multichannel input instead of flattening/interleaving channels. A mono vector and an N×1 capture are accepted.
- Added regression tests for duration at 48 kHz and 96 kHz, non-finite duration, stereo rejection and mono-column acceptance.

These changes are committed but, like the other deep-audit changes above, await a fresh CI run on both supported operating systems.


### AutoEQ configuration audit

- Domain `AutoEqSettings` and the optimizer entry point now reject booleans and non-numeric values in floating-point configuration fields. Python treats booleans as integers; accepting `True` as a gain/frequency/Q setting would silently turn a type error into a valid-looking configuration.
- Added parameterized regression coverage for all numeric settings and for custom configuration objects passed directly to the optimizer.

The full current-head suite remains unverified until the CI workflow runs on this revision.


### Numeric type-safety audit — continuation

A second pass found that MMM and Sweep signal adapters still converted arbitrary arrays to float64 before checking their dtype. This could silently accept boolean/text input and discard the imaginary component of complex recordings. Both cores now accept only real numeric array dtypes (integer or floating point), while retaining the explicit mono / N×1 channel policy. MMM duration, level and normalization-band values also receive explicit real-number checks. Biquad now validates coefficient types before the stability calculation, rejecting booleans and text rather than treating booleans as numeric coefficients.

Regression tests were added for boolean, text and complex signal arrays, invalid MMM scalar types, boolean normalization-band values, and invalid Biquad coefficients.

**Verification:** these changes are committed on the architecture branch. GitHub Actions currently returns no workflow run for the current PR head for either pull_request or push; therefore no test-pass claim is made. Local execution is not available in this repository session. The last confirmed cross-platform CI run remains run 200, which predates the deep-audit series.


### Sweep timing-marker integrity

TimingMarkers now validates its own invariant set at construction: integer and ordered sample positions, positive expected/observed separation, exact consistency between observed separation and marker positions, finite real drift/correlation values, and drift consistency with the measured separation. This prevents a caller-created or corrupted marker object from driving clock correction with internally contradictory metadata. Tests were updated to assert invalid marker objects fail at the model boundary.


### Sweep matched-filter and scalar-input audit

The timing-marker detector previously divided the matched-filter output only by reference-marker energy. This made the score depend on the amplitude of each recording window, allowing a louder unrelated transient to outrank a genuine but quieter marker. Detection now uses normalized cross-correlation with each window's local energy; scores are bounded to 0..1 and remain invariant to uniform recording gain. Regression tests include a louder unrelated transient and gain scaling.

Sweep generation, phase-alignment and coherent-sum numeric parameters now reject booleans/text/complex values instead of silently coercing them. Coherent summation also rejects complex-valued frequency/response arrays rather than discarding imaginary components. These checks are covered by new negative tests.

The matched-filter change passed lint and tests on both Ubuntu and Windows in CI run 234. The additional scalar/type-validation commits were pushed after that run started and require a fresh CI run on the latest head.


### Ruff correction during the Sweep validation pass

The first CI attempt for the scalar-validation patch caught a missing `_finite_real` helper definition (Ruff F821); tests were correctly skipped because lint is a prerequisite. The helper has now been added at module scope. A fresh full CI run is required before treating this correction as verified.


### Sub-sample Sweep arrival estimation

Deconvolution previously reported the impulse-response peak at integer-sample resolution. The peak is now refined with a bounded three-point parabolic interpolation in log magnitude, returning a fractional-sample arrival estimate when the peak is interior and locally concave. Boundary peaks retain the integer estimate. A synthetic fractional-delay FIR regression test checks recovery within 0.25 sample. This is a numerical refinement, not a substitute for acoustic loopback validation or the measured DSP delay quantization.

The missing `_finite_real` helper identified by Ruff F821 was added at module scope. CI run 239 passed Ubuntu lint and tests on that source revision; Windows was still in progress at the last check. The sub-sample change and its test were committed afterward and still require CI on the latest head.


### Fractional-delay fixture correction

CI run 242 exposed a defect in the newly added test fixture, not in the peak estimator: the FIR tap array was labeled from −32 to 32 while the array itself was causal and indexed from 0, unintentionally adding 32 samples to the intended delay. The fixture now uses causal indices 0…64 with the same 32.35-sample fractional delay. The implementation is unchanged. The corrected test is awaiting a fresh cross-platform run.


### DC-invariant marker correlation

The normalized marker detector now also removes the mean from the reference marker and each candidate recording window before computing the normalized correlation coefficient. This makes marker scoring robust to a constant DC offset in the captured signal, in addition to gain scaling and loud unrelated transients. Added a regression test that compares detection and score with/without a large DC offset.

CI run 244 passed lint and tests on Ubuntu for the corrected fractional-delay fixture. Windows was still in progress at the last status check. The DC-offset-invariance changes were committed after run 244 and need a new cross-platform run.


### MMM spectral-overflow guard

MMM now checks the averaged input and reference power spectra for non-finite values before band aggregation and response interpolation. Previously, finite but unrealistically large input samples could overflow during FFT power calculation; the later invalid-bin interpolation path could conceal those infinities by replacing them with neighboring finite values. The analysis now fails explicitly instead of returning a plausible-looking but corrupted response. Added a regression test using finite extreme-amplitude input.


The MMM overflow regression test initially produced an expected NumPy `RuntimeWarning` while exercising the overflow path. The power calculation is now scoped by `np.errstate(over='ignore', invalid='ignore')`; the subsequent explicit finite-spectrum check remains authoritative and still raises the documented `ValueError`. This suppresses only the expected low-level warning, not the validation.


### Sweep measurement-vector integrity

`phase_at_frequency()` and `coherent_sum_responses()` now reject non-finite measurement vectors instead of silently dropping invalid bins and continuing with a partial response. Negative frequency bins are rejected explicitly; the DC bin remains permissible and is excluded from logarithmic interpolation/summation. Added parameterized regression tests for NaN in frequency, magnitude and phase vectors, plus negative frequency axes.


The `np.errstate` cleanup passed full Ubuntu and Windows lint/test jobs in CI run 253. The only remaining pytest warning in that run is the intentional duplicate-ZIP-entry warning from the archive security test.


### Sweep vector-integrity CI verification

CI run 256 passed Ruff and all 178 tests on both Ubuntu and Windows (Python 3.12) for the Sweep non-finite-vector rejection and negative-frequency validation. The run also includes the preceding DC-invariant matched-filter, fractional-sample arrival, and MMM spectral-overflow changes. One pytest warning remains: the archive security test intentionally creates a duplicate ZIP entry to verify rejection.


### Filter magnitude-floor range

`magnitude_db()` now bounds its configurable floor to −6000…0 dB. The previous validation accepted any finite negative value, but sufficiently negative floors underflow `10 ** (floor_db / 20)` to exact zero in float64; a zero floor then yields `−Inf` for zero-response bins instead of a finite numerical floor. Added a regression test for an underflowing floor.



### Acoustic IIR crossover synthesis migration

The legacy magnitude-domain acoustic crossover functionality is being moved into the pure numerical core as `core/crossover.py`. The first port includes ideal Linkwitz-Riley and Butterworth acoustic magnitude targets and single-edge IIR synthesis. It uses only cascaded biquad sections; no FIR representation or FIR processing is introduced. Linkwitz-Riley synthesis retains fixed-Q second-order sections sharing one optimized cutoff, while Butterworth fitting retains the bounded section-count search. The result explicitly describes a magnitude-domain fit and does not claim phase alignment or multi-way acoustic summation.

Regression tests cover LR4's −6 dB crossover magnitude, Butterworth's −3 dB point, supported orders, invalid axes and scalar types, stable IIR section output, and preservation of the measured absolute passband level. This is the first migration increment; joint band-pass synthesis and numerical comparison against legacy fixtures remain outstanding. CI verification is pending for commits 1621a5f and 9a63725.


### Joint acoustic band-pass synthesis and Linkwitz-Riley correction

Added `acoustic_bandpass_target()` and `synthesize_acoustic_bandpass()` to the numerical core. HPF and LPF are optimized jointly against the measured response, with both transition windows included in one objective. The output is a cascade of IIR biquads only; it is not an FIR design and does not claim acoustic phase summation.

The migration audit found a mathematical defect in the legacy Linkwitz-Riley target formula for orders other than LR4: LR2, LR6 and LR8 did not produce the defining −6.0206 dB magnitude at the crossover frequency. The new target uses the squared Butterworth N/2 prototype, so both low-pass and high-pass branches are −6.0206 dB at Fc and their ideal linear magnitudes sum to unity. The IIR realization is generated from two cascaded Butterworth N/2 sections, including correct first-/second-order section combinations, rather than repeating identical Q=0.707 biquads for every order.

Regression tests now check the −6.0206 dB invariant for LR2/LR4/LR6/LR8, low/high magnitude complementarity, exact frequency-response agreement between synthesized IIR sections and ideal LR targets, extreme frequency-ratio stability, joint band-pass recovery, and absolute passband-level preservation.

**Verification status:** code and tests are committed on the architecture branch. GitHub Actions has not returned a workflow run for the current PR head, and the repository cannot be cloned in this execution environment because DNS resolution for github.com is unavailable. These new tests are therefore not yet reported as passed; CI must run before merge.


The crossover target and synthesis paths now account for bilinear-transform frequency warping when a sample rate is known. This makes the digital target agree with the actual IIR response across the measured band, not only near Fc. The joint band-pass objective also calculates log-frequency weights separately across its two disjoint transition windows, avoiding an artificial weighting contribution from the unmeasured gap between them. The response-comparison tests honor the evaluator's explicit −160 dB magnitude floor.


### Acoustic IIR crossover CI verification

CI run 47162500358 passed Ruff and all 210 tests on both Ubuntu and Windows with Python 3.12. This includes the new joint band-pass application use cases, corrected Linkwitz-Riley LR2/LR4/LR6/LR8 targets and realizations, bilinear-prewarped digital target comparison, and the log-frequency weighting fix for disjoint transition windows. The run tested code commit `0447ac95b4b71aead7be1a65950c7afad83d022d`; the current branch head is a subsequent documentation-only commit.


### Awave six-degree phase rotation validation

The coherent acoustic summation path now enforces the A10D phase-rotation grid with zero relative tolerance: only 0…360° values on exact 6° increments are accepted. Previously NumPy's default relative tolerance could admit small off-grid values such as 6.00005°. Added tests for strict rejection and for the expected coherent sum at a valid 6° rotation.

CI run 47163095805 passed Ruff and all 212 tests on Ubuntu and Windows with Python 3.12 for code commit `80a124bdf792b52228aa1a29596bde266244ee4f`.


### RBJ shelf/all-pass filters and DSP profile controls

The pure filter core now provides RBJ low-shelf, high-shelf and second-order all-pass IIR sections. Shelf gain and S-slope, and all-pass Q, are validated. Tests verify the requested shelf asymptotes, zero-gain flatness, all-pass unity magnitude with frequency-dependent phase, and invalid parameter rejection.

The vendor-neutral DSP profile now has typed shelf bands, all-pass bands and per-channel phase rotation. The rotation is constrained to 0…360° in exact 6° steps. JSON serialization/deserialization preserves these controls; older profile documents without the new optional arrays or rotation field still load with neutral defaults. This is a data-model and mathematical-core capability only; it is not a claim that the generic JSON can be imported directly by Awave A10D.

CI run 47163749073 passed Ruff and all 231 tests on Ubuntu and Windows with Python 3.12 for code commit `c749f66bd3662d4e9903e29d0149b8b13edeb6d2`.



### Complete DSP channel response composition

Added a pure-core complex-response composition layer for channel-level controls: preamp gain, physical delay, polarity inversion and the DSP's discrete 6-degree phase rotation. The application use case now translates a typed vendor-neutral DSP channel into an ordered IIR cascade (PEQ, low/high shelf and all-pass), evaluates its complex transfer function, and returns magnitude, unwrapped phase and numerically differentiated group delay.

Group delay uses the standard definition `-d(phi)/d(omega)` on a strictly increasing frequency axis. The calculation rejects non-finite data, duplicate/non-monotonic bins and response zeros where phase derivative is undefined. Physical delay is applied as `exp(-j*2*pi*f*t)`; the constant phase rotation and polarity remain separate controls.

Regression tests cover the complex effect of gain/delay/polarity/rotation, pure-delay group-delay recovery, invalid frequency grids, full filter-chain composition, and the all-pass invariant (phase changes while magnitude remains unchanged).

**Verification status:** these three new source/test files are committed on the architecture branch. GitHub Actions has not yet returned a workflow run for the new head, so the new tests and Ruff status are pending. This layer is a vendor-neutral mathematical/application implementation, not a native Awave A10D file exporter. No FIR capability has been added.


The AutoEQ-to-profile application builder has also been extended without changing its existing defaults: callers can now preserve manually specified shelf bands, all-pass bands and 6-degree phase rotation alongside the generated PEQ filters, delay and polarity. These optional values are validated by the domain channel model. This does not automatically optimize all-pass parameters or claim hardware-specific filter-count limits.


### Phase interpolation and crossover-pair workflow

A numerical audit found that unwrapped phase was being interpolated against log-frequency in two Sweep paths. That is not physically correct between measured FFT bins: propagation delay produces a phase ramp linear in frequency (`phi(f) = -2*pi*f*t`). Phase interpolation in `phase_at_frequency()` and in coherent response summation now uses linear Hz, while magnitude interpolation remains logarithmic. Added pure-delay regressions to lock this distinction down.

Added the application workflow `AnalyzeCrossoverPair`: it reads both channels' phase at the acoustic crossover, uses their common-reference arrival-time difference to choose the nearest 2*pi phase-cycle solution, applies the resulting signed relative delay to the appropriate channel, and calculates the local coherent sum. The output includes the delay recommendation, residual phase and summed response. This is a calculation from measured Sweep data; it does not claim that room/cabin acoustics or DSP quantization have been automatically calibrated.

The calculated DSP channel response value object now copies its arrays and marks them read-only, preventing mutation of a frozen result through NumPy array references.

Regression tests cover linear-Hz phase interpolation for pure delays, coherent sum preservation, positive and negative pair-delay recommendations, missing/same-channel rejection, and response-array immutability.

**Verification status:** these changes are committed on the architecture branch. GitHub Actions has not yet returned a run for this revision; no CI pass is claimed.


### Group-delay resolution audit

The DSP channel response path now calculates IIR-cascade group delay analytically from each biquad's complex transfer derivative. This avoids deriving a delay from unwrapped phase on a sparse logarithmic plotting grid, where a 15 ms delay can advance by more than 180 degrees between high-frequency bins and become aliased. The physical channel delay is added as an exact constant. The generic sampled-response group-delay helper remains available, but its contract now explicitly requires a grid dense enough to keep adjacent true phase changes below pi.

DSP channel response phase is returned wrapped to [-pi, pi] rather than presenting a potentially incorrect unwrapped curve on a sparse grid. The complex response remains authoritative; phase unwrapping for display must use a sufficiently dense frequency grid or a dedicated interpolation strategy.

The analytic result is cross-checked against the numerical phase derivative on a dense linear-frequency grid for a mixed PEQ, all-pass and high-shelf cascade. A separate regression verifies exact recovery of 15 ms delay on a 20 Hz…20 kHz logarithmic grid.

**Verification:** CI run 47191222167 passed Ruff and all 253 tests on both Ubuntu and Windows with Python 3.12 for source commit `cd576af0623c948c38975012e5b06dad9837519d`. The subsequent commit `97bcecde1884c8c1ca2bcb051fc9f9caaa90a28b` changes documentation only.



### Crossover alignment with explicit DSP phase controls

A review found that `AnalyzeCrossoverPair` calculated its delay recommendation from measured phases alone, while the subsequent coherent-sum preview also applied user-specified polarity inversion and constant phase rotation. This could make the recommended delay inconsistent with the preview whenever either control was non-neutral.

The workflow now incorporates the selected channels' polarity and 6-degree phase-rotation values into the phases used for delay-cycle selection. The same controls are then passed unchanged into the coherent-sum calculation. Added synthetic regressions verify the predicted 0.25 ms reference delay for a +90-degree reference rotation at 1 kHz, the -0.5 ms measured-channel delay for an inverted measured channel, and strict boolean validation for polarity.

**Verification status:** implementation and tests are committed; a fresh Ubuntu/Windows CI run has not yet been returned. No test-pass claim is made for this change.


### Strict phase-rotation validation in crossover alignment

The crossover alignment use case now validates phase rotation before calculating a delay recommendation, rather than relying on the later coherent-sum call to reject malformed values. It rejects booleans, text, non-finite values, values outside 0–360 degrees, and values not on the 6-degree increment grid. Real numeric scalar types are accepted. Regression coverage includes invalid boolean, text, off-grid, NaN and out-of-range values.

**Verification status:** code and regression tests committed; CI results for this revision are not yet available.
