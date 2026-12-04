# USB microphone and playback boundary

AwaveSQ's measurement input is intentionally limited to **USB measurement microphones**.
The application must not expose built-in laptop microphones, analog microphone inputs,
XLR/phantom-powered microphones, or external analog microphone preamplifiers as supported
measurement sources.

The measurement microphone and playback endpoint are independent devices:

- Input: a positively identified USB Audio Class microphone, with stable device identity,
  advertised sample rates/channel count, and its own calibration file and orientation.
- Output: a separately selected computer audio playback endpoint connected to the DSP.
  It is not required to be USB and must never be assumed to share the microphone's clock.
- Reference: the generated digital stimulus is retained as a known reference signal;
  Sweep timing markers and measured clock drift must account for independent device clocks.
- Calibration: calibration file, file hash, microphone identity, orientation (0°/90°),
  and valid frequency range belong to the measurement provenance.

A backend must carry the operating-system USB PnP instance/parent identifier as transport evidence
(e.g. a Windows PnP ID beginning with `USB\\VID_` and containing `&PID_`) before an endpoint can be enumerated as a supported USB microphone. When VID/PID fields are also supplied, they must match the PnP identifier. A generic PortAudio device
name or the fact that an endpoint has an input channel is not sufficient proof that it is USB.
If transport cannot be verified, the endpoint must be reported as unsupported/unknown rather
than presented as a USB measurement microphone.

The first hardware adapter targets Windows PortAudio/sounddevice. It enumerates Windows AudioEndpoint PnP records, walks parent-device links, and accepts an input endpoint only when its PortAudio name maps uniquely to an endpoint whose parent chain contains a USB VID/PID identifier. WASAPI is preferred. If no matching WASAPI input exists, a uniquely named MME or DirectSound input may be used as a fallback; duplicate aliases are not selected. For the EM-01, this fallback exposes only a capability-probed 48 kHz shared-mode path and does not claim WASAPI-exclusive or bit-perfect capture. Supported rates are actively probed through PortAudio rather than inferred from a device default rate. Playback is enumerated independently and is not constrained to USB.

The application layer defines separate USB-microphone capture and playback ports. Hardware
libraries remain in infrastructure adapters; the numerical core and domain models do not
depend on USB, PortAudio, WASAPI, CoreAudio, or ALSA. Device capability negotiation must
reject unsupported sample rates/channels instead of silently resampling or remapping.

Physical acceptance must cover USB unplug/replug, stable identity, exclusive/shared-mode
behavior, sample-rate negotiation, dropped/overrun frames, playback underruns, independent
clock drift, calibration-file selection, and a complete MMM/Sweep capture on Windows.


## Eversolo EM-01 profile recognition

The Windows PnP enumerator now reads the USB parent manufacturer and bus-reported product strings in addition to the VID/PID instance path. The application recognizes the Eversolo EM-01 only when the endpoint/USB-parent strings explicitly identify both Eversolo and EM-01. The profile constrains capture to mono at 48 kHz, matching the manufacturer's 24-bit/48-kHz single-channel ADC specification; Windows shared-mode resampling rates are not advertised as native microphone rates.

The manufacturer's published specification does not publish a VID/PID pair or guarantee that the USB descriptors expose the marketing model name. If Windows reports only generic USB Audio Device strings, automatic model recognition intentionally returns unknown. The endpoint remains eligible as a verified USB microphone, but EM-01-specific assumptions and calibration must not be applied. A manual profile override is not yet exposed in the UI.

See [USB MMM and Sweep compatibility](USB_MMM_SWEEP_COMPATIBILITY.md) for mode-specific signal, resolution, calibration, clock and acceptance requirements.


### Per-device calibration assignments

A persistent registry stores the selected 0° and 90° calibration files per USB device. Matching requires the actual Windows USB serial-number property; the final segment of a PnP instance ID is not treated as a serial number. The file's SHA-256 is verified on each load. Assignments are not shared across two units of the same microphone model. Generic USB models can also receive a calibration when VID/PID and a verified serial are available.

The measurement workspace exposes orientation selection, calibration file assignment, calibration-range coverage and a format-only pre-flight check for MMM/Sweep. This is not yet an acquisition-ready status: capture/playback streams, actual levels and clock-domain synchronization still need to be verified.
