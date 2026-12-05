# Measurement mode preparation: MMM vs Sweep

The two measurement modes are separate procedures. A completed preparation for one mode must never authorize the other mode.

## MMM — spatial moving-microphone measurement

The microphone is held by the operator and moved through the defined region around the listener's head/ear positions while the periodic stimulus is playing. This spatial movement is part of the measurement method, not an error condition.

Before starting, the UI must explain and obtain explicit confirmation that:
- the listener remains in the normal listening position;
- the operator will move the microphone through the intended head-area path, including both ear regions, without touching or obstructing the microphone;
- microphone orientation matches the selected calibration file;
- the microphone is not accidentally left fixed at one point for the whole run.

The UI must not instruct the user to mount the microphone on a rigid stand for spatial MMM. It should show the active spatial movement procedure and progress.

## Sweep — fixed-position impulse-response measurement

The microphone must be mounted rigidly on a stand at the defined listening position. Its capsule position and orientation must remain unchanged for the entire sweep and for every repeat intended to be compared or combined.

Before starting, the UI must explain and obtain explicit confirmation that:
- the stand is stable and the microphone is rigidly secured;
- the capsule is at the selected listening point and has the intended orientation;
- nobody will touch, move, rotate or adjust the microphone during the sweep;
- repeated measurements in one comparison set will use the same microphone position and orientation.

Any accidental movement invalidates the affected Sweep take for phase, impulse, timing and repeatability comparisons. The take must be discarded and reacquired after the microphone is restored and the position is re-established. Do not silently average or combine takes made at different positions.

## Shared preflight

Each mode independently requires the selected USB microphone, verified calibration/orientation, successful mode-specific sample-rate/channel compatibility, verified output routing, and a passing ambient-noise preflight with matching microphone/calibration provenance.

Changing mode resets all preparation confirmations. The software cannot infer physical microphone movement from ordinary USB audio samples; the fixed/moving setup is an explicit operator attestation, not an automated motion sensor.

## Software enforcement

`application/use_cases/measurement_preparation.py` implements an immutable mode-specific checklist. It rejects cross-mode confirmations and blocks the ready transition until all common and mode-specific requirements are confirmed. The UI must bind separate checklists to the MMM and Sweep screens and call `require_ready()` immediately before acquisition. Acquisition APIs must not silently bypass this gate when invoked through the desktop workflow.

## Acceptance criteria

- MMM screen says the microphone must be moved through the listener's head area.
- Sweep screen says the microphone must be rigidly fixed and must not move.
- Switching modes clears all prior confirmations.
- The two mode-specific confirmations cannot be substituted for each other.
- An incomplete checklist cannot start acquisition.
- A Sweep series is position-consistent; movement invalidates the affected take.
- No UI text suggests that moving MMM microphones or fixed Sweep microphones share one generic preparation procedure.


## Desktop preparation panel

The Measurement workspace now presents a mode-specific preparation panel tied to the selected MMM/Sweep mode. Switching the mode clears the physical confirmation. The MMM panel instructs the operator to move the microphone smoothly through the head/ear listening area; the Sweep panel instructs the operator to secure the microphone on a stable stand at one fixed listening point and invalidate/repeat a take after any movement.

The panel does not claim that physical conditions are sensor-verified. It records explicit operator confirmations only. USB microphone presence and loaded calibration are reflected from the current device/calibration state.

The shared acoustic preflight is now wired to the Windows USB audio backend:
- A separate compatibility check must pass for the selected mode's sample rate, input/output channel counts and microphone profile. Any device, calibration/orientation or mode change invalidates this result.
- It opens the selected USB microphone and the independent playback endpoint at one common supported sample rate.
- For each measurement output channel (L and R; mono if the endpoint exposes only one channel), it captures a 5-second quiet baseline, then plays an exact periodic pink-noise probe at -30 dBFS peak and captures 8 seconds of active response.
- Baseline and active recordings must match microphone identity, input channel, sample rate, analog-gain metadata, calibration-file SHA-256 and orientation.
- The active capture must exceed the background by at least 30 dB in every valid one-third-octave analysis band in the selected 20 Hz–20 kHz working range. Invalid/under-noise bands, clipping, callback loss, frame gaps, non-monotonic timestamps, DAC underruns and incomplete callback coverage fail the test.
- The probe is run independently through each measurement output channel (up to stereo). The UI then requires the operator to confirm that the signal was heard from the intended speaker group(s); acoustic SNR alone cannot identify the physical speaker or prove the DSP's internal routing.
- Input gain is recorded as unknown (None) because the application does not control or read back microphone analog gain. The operator must keep gain and system volume unchanged throughout the baseline/probe sequence.
- The test runs in a worker thread. Device/mode/calibration controls are locked while it runs, and the window cannot close while it owns live audio streams.

A successful SNR result sets the noise-preflight gate. Output routing is marked verified only after the operator's separate listening confirmation. Changing microphone, output device, calibration/orientation or measurement mode invalidates the result. MMM/Sweep physical confirmations remain separate and are reset on mode changes.

The remaining limitation is explicit: the desktop does not yet start MMM or Sweep acquisition from this checklist, and the application does not automatically detect microphone motion or identify a speaker. MeasurementPreparation.require_ready() remains the mandatory gate for future acquisition entry points. Physical acceptance with the Eversolo EM-01, Windows WASAPI endpoints and the actual DSP/speaker routing is still required.


## Automatic level setup

The desktop action now runs Auto Level Setup together with the acoustic SNR/routing preflight. It tests each selected output channel independently, starting at -30 dBFS and adapting the digital test-signal amplitude in 6 dB steps within -48…-12 dBFS. The search lowers the stimulus if the recorded peak exceeds -6 dBFS and raises it only when the bandwise SNR gate fails. Each attempt opens a fresh capture/playback session.

A channel passes only when bandwise SNR passes and measured ADC headroom is at least 6 dB. The result reports the selected stimulus level, recorded peak/RMS, headroom, SNR band count and attempts. The microphone analogue gain is explicitly reported as unavailable/unknown; the current Windows backend does not expose a verified hardware-gain control. The application does not alter Windows volume, DSP gain or amplifier gain.

This automatic setup currently precedes the existing acoustic routing/noise confirmation. MMM and Sweep still require separate mode-specific acquisition-level monitoring. Thresholds are initial engineering limits and require physical validation with supported USB microphones and the real DSP/audio chain.
