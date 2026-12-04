# Auto Level Setup

Auto Level Setup is a measurement stage, not a Windows-volume or DSP-gain controller. It selects a safe test-signal amplitude independently for each playback output channel and verifies the USB microphone recording's SNR and digital headroom.

## Current implementation

- Starts at -30 dBFS periodic pink-noise stimulus.
- Uses 6 dB steps. If the ADC peak exceeds -6 dBFS, it reduces the stimulus. If bandwise SNR fails, it increases the stimulus.
- Never raises the stimulus above -12 dBFS or lowers it below -48 dBFS.
- Requires at least 6 dB measured ADC headroom and a passing bandwise SNR check.
- Fails closed on clipping, invalid capture data, or failure to meet both criteria within the bounded attempt count.
- Measures each output channel independently. Each attempt must use a fresh audio session.
- Stores the selected stimulus level, measured peak/RMS, headroom, SNR band counts and number of attempts.
- Reports microphone hardware gain as `not_exposed` and `None`. No unsupported USB gain API is assumed.

The -12 dBFS target peak and 6 dB headroom are initial engineering thresholds, not a claim of a universal microphone standard. Actual microphone sensitivity, analogue gain and acoustic system gain vary. The algorithm therefore bases decisions on captured samples and measured SNR rather than a fixed sensitivity assumption.

## What the application does not change

- Windows master volume or endpoint volume.
- DSP input/output gain, amplifier gain, or head-unit volume.
- USB microphone analogue gain unless a future backend exposes a verified, writable control and read-back path.

The operator must establish a safe listening level before the test and keep external volume/gain unchanged during the sequence. A digital playback-level adjustment cannot repair a clipped ADC signal; clipping always invalidates the attempt.

## MMM and Sweep

The common level search establishes a conservative test-signal range. The actual MMM and Sweep acquisition paths now perform their own capture-domain level monitoring:
- MMM accumulates peak/RMS, headroom and near-clipping statistics over the exact accepted ADC samples. Any full-scale/clipped sample aborts the moving-microphone run; the playback level is not changed mid-run.
- Sweep performs the same statistics over the full stimulus response plus requested acoustic post-roll. Any clipped ADC sample rejects the recording before analysis.
- Both result types retain immutable level metrics, including peak and RMS dBFS, headroom, clipped-sample fraction and near-clipping fraction. This monitor does not claim SNR on its own; the ambient-noise preflight remains a separate requirement.

The desktop preparation action now runs Auto Level Setup together with the acoustic routing/noise validation. Each adaptive attempt repeats the quiet baseline so the active response is compared against a current background capture. The workflow still requires physical validation with the Eversolo EM-01, other supported USB microphones, Windows WASAPI and the actual DSP chain before hardware-gain support or universal thresholds can be claimed.

## Safety and invalidation

A new setup is required after changing the USB microphone, output device/channel mapping, sample rate, calibration file/orientation or external gain/volume. Do not compare absolute levels from sessions whose analogue gain or external volume changed. The setup cannot identify a physical speaker from SNR alone; operator confirmation of the intended speaker route remains necessary.
