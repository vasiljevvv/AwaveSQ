# Measurement and tuning methodology — GDProjects reference

This document translates the four supplied GDProjects articles into implementation requirements for AwaveSQ. It is a methodology reference, not a claim that the articles' particular vehicle settings or REW screenshots are universal defaults.

## Source material

- [MMM: Moving Microphone Method](https://gdprojects.ru/caraudio-tuning-process-mmm/)
- [Filters and automatic equalization](https://gdprojects.ru/caraudio-tuning-process-eq/)
- [Automatic equalization and SPL levels](https://gdprojects.ru/caraudio-tuning-process-eq-levels/)
- [Time alignment and phase matching with a USB microphone](https://gdprojects.ru/caraudio-tuning-process-time-alignment-usb/)

## 1. Measurement modes must remain distinct

### MMM — spatially averaged magnitude response

Purpose: estimate the tonal balance over a small listening-area volume, reducing sensitivity to centimetre-scale microphone-position changes and local reflection comb filtering.

Requirements:
- Generate a periodic pink-noise stimulus with a documented, repeatable level and loop period.
- Acquire microphone input and an electrical playback reference simultaneously when the hardware path supports it.
- Show a live RTA and a stable averaging/settling indicator; record actual capture duration and number of valid spectral blocks.
- Guide the operator to move the microphone continuously and consistently through the defined listening region (ear-to-ear and modest vertical/depth variation), without leaving the listening area.
- Store the microphone calibration identity/hash, calibration orientation, sample rate, device/routing, gain, stimulus level, FFT/segment and averaging settings with the measurement.
- Provide repeat captures and compare their response curves to quantify repeatability.
- Report clipping, low signal, missing reference, dropped/invalid blocks, spectral resolution and frequency-dependent confidence.
- Preserve the unnormalized and calibrated result. Any normalization band must be explicit and editable.
- MMM is magnitude-only. It must not be used to infer impulse arrival, phase, group delay or coherent crossover summation.

Implementation note: do not call a moving-microphone capture a spatial average unless the acquisition/averaging process actually covers the intended listening volume. Keep the existing power-spectrum-ratio approach as a candidate estimator, but add coherence/SNR/clipping validity and test it against known synthetic transfer functions and real captures.

## 2. Individual-driver measurement and equalization

The workflow is per physical acoustic source/channel, not one EQ for the entire system.

1. Establish a safe baseline routing and conservative level. Disable unrelated drivers for isolated measurements.
2. Measure each driver over its usable range. Do not remove protection filters from vulnerable drivers merely to obtain a nominally full-range plot.
3. Inspect the unsmoothed or lightly smoothed response for narrow cancellations, resonances and measurement defects.
4. Choose electrical HPF/LPF filters to achieve the desired *acoustic* crossover slopes after combining the driver's natural response, enclosure, cabin and DSP filters.
5. Calculate PEQ against a per-driver target curve, with explicit optimization range, filter count, gain limits, Q limits and available A10D filter resources.
6. Compare the predicted response with a new measurement after applying the filters. Do not treat the optimizer's predicted curve as proof of the acoustic result.
7. Revisit crossover and PEQ together where one affects the other.

Smoothing is a view/optimization choice, not a replacement for raw data. Provide at least:
- high-resolution diagnostic view to expose narrow peaks/cancellations;
- practical optimization view with configurable frequency-dependent smoothing;
- unsmoothed data always retained.
The GDProjects article gives example smoothing choices of 1/12 octave below 100 Hz, 1/6 from 100 Hz to 1 kHz and 1/3 above 1 kHz. These are presets to compare, not hard-coded truth. Users must be able to change them, and optimization must not conceal narrow dangerous peaks or attempt to fill deep spatial nulls.

### Cancellation and boost policy

- Detect narrow/deep dips and flag likely destructive interference when supported by spatial variance, phase or multi-position evidence.
- Do not automatically boost a deep cancellation. A boost is allowed only when the response is repeatable, the required headroom and driver excursion/power limits are known, and a post-filter measurement confirms benefit.
- Offer a cautious diagnostic option for shaping the shoulders of a notch, but require verification and make clear that this does not repair the cancellation itself.
- Keep target curves per driver and derive band-limited targets from the chosen system target and acoustic crossover plan.

## 3. SPL level matching is its own operation

After individual response shaping, measure and align the acoustic output levels of the drivers before final combined tuning.

Requirements:
- Use a defined measurement signal, bandwidth, averaging and reference position/region for level comparison.
- Compare only valid, overlapping or explicitly defined passbands; do not compare arbitrary broadband RMS values from drivers with different bandwidths.
- Store measured SPL, selected reference band, applied channel gain and uncertainty.
- Predict digital headroom across the *complete* signal chain, including existing gain, crossover, PEQ, shelves and summed signal where applicable.
- Warn about low-frequency boosts and estimated amplifier/driver power or excursion risk. Do not infer safe excursion without driver/enclosure/limit data.
- Verify level changes with a new measurement.

## 4. Time alignment and phase alignment are not interchangeable

The application must expose separate analysis results and objectives.

### Measurement timing integrity

- Support a true common clock/electrical loopback reference where the interface provides it.
- Support acoustic timing reference when suitable, with an explicit reference-speaker identity and reference-session ID shared by all measurements in a comparison.
- Do not assume a high-frequency acoustic marker can be reproduced by a subwoofer or a heavily high-passed midbass. In such cases use a valid common electrical reference or a reference channel that is captured simultaneously and whose route is unchanged.
- For independent USB playback and USB microphone clocks, estimate drift from repeated markers or another validated method; report confidence and reject measurements when drift cannot be corrected reliably.
- Persist device IDs, channel routing, timing-reference identity, marker configuration, clock correction and acquisition session ID.
- Never combine phase/arrival data from measurements with different or unknown timing origins.

### Arrival-time estimate

Do not define arrival time as the largest impulse-response sample. Estimate direct-sound onset using a documented onset/correlation/energy method with confidence, and retain the impulse peak as a separate diagnostic. Reflections, driver resonances and crossover phase can move the largest peak.

### Alignment objectives

- For midrange/high-frequency drivers, estimate relative direct-sound arrival and evaluate phase/summation around each crossover independently. Time alignment is not a substitute for checking polarity and phase.
- For subwoofer-to-midbass integration, optimize coherent phase and magnitude summation across the actual overlap band. Do not force geometric arrival-time equality if subwoofer/enclosure/cabin group delay makes that acoustically inappropriate.
- Evaluate the complete overlap band, not just phase at one crossover frequency. Report the objective function, usable frequency coverage, ambiguity and predicted summed response.
- Consider polarity, delay, supported phase rotation and All-Pass candidates. A candidate is not accepted until a new acoustic measurement verifies it.

### A10D constraints

The Awave A10D target profile is IIR-only:
- no FIR filters or FIR-based workflow assumptions;
- PEQ, HPF/LPF, Low/High Shelf and All-Pass where supported by the device profile;
- channel delay constrained to 0–15 ms;
- polarity inversion;
- phase rotation from 0° to 360° in 6° increments.

All candidate generation, prediction and validation must use these actual capabilities. All-Pass and phase rotation must be evaluated for side effects outside the intended overlap band. The phase-rotation transfer model must be characterized against real A10D hardware before it is treated as calibrated device behavior.

## 5. End-to-end tuning workflow

1. Configure safe routing, output channels and protected operating bands.
2. Capture baseline individual-driver measurements.
3. Capture MMM per driver where appropriate for spatially averaged tonal balance.
4. Establish acoustic crossover targets and per-driver target curves.
5. Select electrical crossover filters and calculate constrained per-driver PEQ.
6. Apply settings and remeasure each driver.
7. Match acoustic SPL levels using defined passbands and headroom checks.
8. Acquire timing-reference-compatible Sweep/IR measurements.
9. Align mid/high arrival and crossover phase; separately optimize sub/midbass phase summation.
10. Evaluate All-Pass/phase-rotation alternatives only where useful and within device limits.
11. Measure combined pairs and the complete system; compare with predictions and target.
12. Repeat MMM for final tonal-balance validation and save a complete measurement/settings provenance snapshot.

The UI must make this order visible but allow expert users to revisit earlier stages. A later change to crossover, PEQ, gain, polarity, delay or phase invalidates dependent predictions and should mark relevant measurements/results as stale.

## 6. Validation gates

A method is not production-ready because its numerical unit tests pass.

- Synthetic MMM: known magnitude responses, independent clock drift, noise, clipping, channel imbalance, calibration correction, finite resolution and repeatability.
- Sweep/IR: known direct arrivals, fractional delays, polarity, reflections, long tails, independent clocks, marker failures and frequency-dependent confidence.
- EQ: deep cancellations, narrow peaks, limited PEQ count/Q/gain, Nyquist boundaries, full-chain headroom and post-filter prediction error.
- Alignment: known fractional delays, polarity, LR crossover families, PEQ/shelves/All-Pass, phase rotation, subwoofer group delay and reflected responses.
- Hardware acceptance: real USB microphone calibration, real playback/capture routing, repeated measurements, acoustic reference identity and physical Awave A10D read-back/verification.

## 7. Engineering priority

1. Duplex audio I/O, device discovery/routing and acquisition provenance.
2. Correct Sweep IR windowing, direct-arrival confidence and shared timing-reference identity.
3. MMM validity masks: coherence/SNR, clipping, spatial repeatability and honest low-frequency resolution.
4. Full A10D IIR transfer model including HPF/LPF and 15 ms delay limits.
5. Band-optimized crossover alignment with polarity, phase rotation and All-Pass candidates.
6. Per-driver EQ, SPL matching and full-chain headroom with measurement verification.
7. Measurement-backed Advisor tools. Executor remains unavailable until a native A10D adapter, read-back and explicit approval are implemented.
