# MMM and Sweep compatibility with USB measurement microphones

## Eversolo EM-01 hardware profile

The published EM-01 specification states:

- USB Type-C, USB Audio Class 1.0 (UAC1.0), plug-and-play.
- Internal ADC: 24-bit / 48 kHz.
- One omnidirectional measurement channel.
- 6 mm electret capsule.
- 20 Hz–20 kHz, ±1 dB only when the individual microphone calibration file is applied.
- Sensitivity: −13 ±2 dBFS at 1 kHz (the published specification does not define a complete SPL calibration procedure).
- A-weighted noise: −84 dBFS at +30 dB IGPA.
- Maximum SPL: 130 dB SPL at 1 kHz, 1% THD.

The official published specification does not state a USB VID/PID pair or promise that the Windows USB descriptors contain the marketing model name. Therefore AwaveSQ must not identify EM-01 from an invented VID/PID. Automatic recognition uses explicit Windows USB-parent manufacturer/product metadata and the WASAPI endpoint name. If Windows exposes only a generic USB Audio Device string, the device remains an unidentified USB measurement microphone. A manual profile override is a future UI task; until then the software must not apply EM-01-specific assumptions or calibration automatically. False-positive identification is worse than a conservative unknown result.

When EM-01 is positively identified, the application profile is fixed to mono, native 48,000 Hz, 24-bit ADC. The capture backend probes WASAPI exclusive mode separately from shared mode and records whether exclusive 48 kHz capture is supported. It opens EM-01 with WASAPI exclusive settings; if exclusive mode is unavailable, the microphone remains visible but pre-flight and stream opening reject measurement. Windows shared-mode resampling rates are never advertised as native EM-01 rates.

## MMM

### Stimulus

Use periodic pink noise, not white noise and not a fresh independently generated random block on every playback buffer.

The current core generator creates a periodic signal by inverse-transforming a random spectrum weighted by 1/sqrt(frequency), giving approximately 1/f power spectral density. The returned array is one seamless period. The acquisition layer must loop this exact buffer continuously, without inserting silence or applying a fade at every loop boundary. A short fade may be used only at the start and end of the complete measurement, outside the analysis interval.

The reference automotive MMM preset uses a 65,536-sample rectangular window, 93.75% overlap (4,096-sample hop), no smoothing, and a 1/48-octave RTA display. AwaveSQ's MMM domain settings now default to `window_type="rectangular"`; Hann remains an explicit alternative for non-periodic or unsynchronized captures. Rectangular processing is valid only when the exact periodic stimulus is continuous and its period is aligned to the analysis window. The future acquisition engine must establish and verify that alignment; if it cannot, it must warn or use the explicitly selected Hann mode rather than silently pretending the reference method is synchronized.

The signal level parameter is a **sample-peak dBFS** value, not RMS dBFS. The safe application default is −12 dBFS peak, matching the MMM acquisition setting; −3 dBFS remains available as an explicit user choice after a level check. Do not equate digital level with acoustic SPL. Verify the USB capture peak/RMS and DSP/speaker output before increasing the stimulus. Keep sufficient headroom for program material and DSP gain.

### EM-01 settings

- Capture: mono, 48 kHz, channel 0.
- Playback: independent selected output device; use the same nominal 48 kHz where supported.
- Do not resample the EM-01 capture stream. Use WASAPI exclusive mode; do not measure through Windows shared-mode resampling.
- Apply the correct individual microphone correction file before interpreting the response. Calibration orientation is part of the measurement: retain separate 0° and 90° calibration selections when both are supplied by the user. Never silently substitute one orientation for the other.
- The capture is invalid if any USB input overflow, missing frames, non-finite samples, or clipping occurs.
- The playback reference must be the exact periodic stimulus sequence and loop phase used for playback, or a separately acquired electrical loopback/reference. A nominal signal array with no loop/clock alignment is not sufficient for narrow-band ratio accuracy when independent playback and USB ADC clocks drift.

### Resolution and averaging

At 48 kHz, a 65,536-sample analysis window has 0.732 Hz FFT-bin spacing. The existing 1/48-octave output grid is denser than the available FFT resolution at low frequencies; nearest-bin fallback does not create real resolution. AwaveSQ must expose its resolution-confidence mask and prevent low-confidence bass bins from driving AutoEQ. For the EM-01 and a 20–70 Hz subwoofer band, the current 65,536-sample window is not a high-resolution 20 Hz measurement. A longer window or coarser fractional-octave analysis is needed, with the longer spatial averaging window and motion sensitivity made explicit.

AwaveSQ now defines reference processed-frame targets by driver class: wideband 90–100 (default 100), midrange/midbass 70–80 (default 80), and subwoofer 40–50 (default 50). These are counts of overlapping RTA frames, not independent spatial samples. Capture duration is calculated exactly as `(window_samples + (frame_count - 1) × hop_samples) / sample_rate`; at 48 kHz, 65,536 samples, 4,096 hop and 100 frames this is 9.8133 s. The duration helper is available to the future acquisition workflow; the existing 10 s settings are not silently overridden.

The current 4,096-sample hop at 48 kHz is 85.3 ms and overlaps a 65,536-sample window by 93.75%. The raw segment count is not the number of statistically independent averages. UI labels and quality reports must distinguish processed segments from effective independent averages; they must not present the segment count as independent statistical confidence.

AwaveSQ now estimates an effective number of Welch averages from the normalized overlap correlation of the Hann windows. The UI reports both processed segments and this estimate. It is a statistical diagnostic under stationary-signal assumptions, not a confidence interval; moving-microphone MMM is spatially non-stationary, so it must not be used as a substitute for position coverage or repeat measurements.

MMM is a spatial/time average. Moving the omnidirectional EM-01 smoothly through the defined listening region is intentional. Temporal coherence can fall because the microphone moves through different acoustic positions; it is a diagnostic, not a stand-alone reason to reject the MMM response. Do not confuse MMM spatial averaging with a stationary single-position transfer-function measurement.

## Sweep

- EM-01 capture: mono, 48 kHz, channel 0, with its individual calibration correction.
- Playback: stereo output at 48 kHz. The current stimulus places the sweep on the selected playback channel and the two timing markers on the right playback channel. The USB microphone records the acoustic result as a single mono channel; it does not need a stereo input.
- The two markers are acoustic timing references, not electrical loopback channels. They must be emitted by the configured reference speaker and be audible at the microphone.
- The current marker band is 1.5–12 kHz, inside the EM-01 published response range. The default logarithmic sweep spans 20 Hz–20 kHz, which is the microphone's calibrated band edge; do not extend the upper limit beyond 20 kHz for this profile.
- Reject capture overflow, clipping, missing frames, weak/ambiguous marker correlation, excessive marker-derived clock drift, or incomplete tail capture. Do not silently repair a failed timing measurement.
- The magnitude calibration file corrects frequency response, but the published EM-01 documentation does not provide a phase calibration. Absolute microphone phase therefore must not be claimed as corrected. Relative speaker comparisons made with the same microphone, orientation and acquisition chain can still be useful, but the microphone's own phase response remains in the measured chain.

## Shared constraints and acquisition provenance

Store the exact USB PnP identity, USB parent manufacturer/product, serial number, selected channel, actual opened sample rate, buffer size, calibration file path/hash, calibration orientation, output endpoint, stimulus settings, overflow/underflow counts, timing marker results, and measurement start/stop metadata with every measurement.

A device appearing in enumeration is not proof that its stream can be opened. Before MMM or Sweep starts, perform an explicit open-mode validation and a low-level input test. Never silently switch to a laptop microphone, a different USB device, a different sample rate, or an uncalibrated profile.

Physical acceptance with the user's own EM-01 is still required: confirm the Windows PnP strings, mono 48 kHz open, actual capture format, calibration selection, clipping/headroom, and complete MMM/Sweep acquisitions. Automated fake-backend tests cannot establish the real USB descriptors or hardware timing behaviour.


## Calibration assignment and application

AwaveSQ now has a persistent calibration registry. A user selects a calibration text/CSV/FRD file for the currently selected USB microphone and explicitly assigns its orientation as 0° or 90°. The assignment is keyed to the detected model profile (or USB VID/PID for an unknown model), actual USB serial number, and orientation. A device without a verified serial number cannot receive an automatic calibration assignment. This prevents a calibration from one physical EM-01 being silently applied to another unit of the same model.

The registry stores an absolute file path and SHA-256 digest. The digest is checked every time the assignment is resolved; a missing or modified file invalidates the assignment until the user registers it again. The UI displays the file's actual frequency span and warns when it does not cover the model's full published band. It does not extrapolate calibration outside the file's frequency range.

Sweep application analysis now supports microphone magnitude correction from the selected CalibrationCurve. The correction is added in dB to magnitude only. Frequencies outside the calibration file are marked invalid (NaN magnitude plus a validity mask). Microphone phase is left unchanged because the EM-01 manufacturer does not provide a phase calibration file.

MMM already accepts a CalibrationCurve at its application boundary. The calibration store and UI assignment are implemented, but automatic injection of the resolved curve into the actual MMM/Sweep acquisition workflow remains pending because hardware acquisition is not yet connected. The pre-flight button checks the selected default MMM/Sweep format and reports warnings/errors; it does not open streams, perform a level check, or certify clock synchronization.


## WASAPI mode

The Windows adapter explicitly probes the EM-01's 48 kHz input in WASAPI exclusive mode. The shared-mode capability probe is kept separate and cannot certify native ADC operation. If exclusive mode cannot be opened (for example, another application owns the endpoint), the measurement is blocked instead of silently falling back to shared mode. The stream-open operation repeats the exclusive-mode setting and can still fail if the device state changes after enumeration.
