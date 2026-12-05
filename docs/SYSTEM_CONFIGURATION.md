# Vehicle system configuration

## Purpose

Project creation starts by defining the physical speaker topology, DSP channel
capacity and the single system-wide target curve. The configuration is a
domain object, independent of Qt widgets, audio capture and DSP filter design.

## Vehicle layout

The first supported layout exposes four selectable zones:

- Front pillars: fullrange or tweeter, left and right.
- Front doors: midbass or coaxial, left and right.
- Rear doors: midbass or coaxial, left and right.
- Trunk: subwoofer.

Each physical speaker has a stable UUID, display name, position, side, type,
enabled state and one or more DSP channel assignments. The UI will render the
vehicle as an interactive top-view illustration and open a speaker inspector
when a location is selected.

## DSP routing rules

The user enters the number of DSP channels available to the system. Channel
numbers are one-based and must fit that capacity. A channel can be assigned to
only one enabled physical speaker. Every non-subwoofer speaker uses exactly
one channel. A subwoofer may use one or two channels. Free channels remain
visible and unassigned; channel count is not inferred from the number of
speakers.

A later extension may model a bridged/summed output or multiple physical
subwoofers explicitly. Those must not be silently conflated with a single
subwoofer driven by two independent DSP outputs.

## Acoustic crossover targets

Each speaker can have an optional acoustic HPF and an optional acoustic LPF.
Either can independently be absent, meaning that boundary is disabled. The
target stores filter family, slope and frequency. The initial slope domain is
6–48 dB/oct in 6 dB steps; Linkwitz–Riley permits even orders (12, 24, 36,
48 dB/oct).

These are acoustic targets supplied by the user or measured from the installed
speaker. They are not electrical filter coefficients or DSP settings. The DSP
optimizer must later derive electrical IIR filters from measured complex
speaker/cabin transfer functions and the desired acoustic sum. No FIR is used.

## Target curve

The project configuration references one existing project target curve by UUID.
The project aggregate must validate that the referenced curve exists. The
overall target remains separate from individual speaker operating bands and
from each speaker's measured response.

## Validation

Configuration validation rejects duplicate speaker IDs, invalid speaker types
for their locations, duplicate DSP channel assignments, channel numbers outside
the configured capacity, invalid subwoofer channel counts, and incorrectly
typed or ordered acoustic crossover boundaries.

## Current implementation status

- Immutable domain model is integrated into the Project aggregate.
- The .awavesq manifest persists the system configuration and loads older
  projects without it.
- Project creation opens a configuration dialog with a schematic top-view
  vehicle map, seven selectable speaker positions, speaker-type selectors,
  DSP channel assignments, optional second subwoofer output, independent
  acoustic HPF/LPF controls and a custom target-curve point editor.
- The overview reports active transducers, DSP channel usage and target curve.
- Domain, archive round-trip and UI-level tests cover core configuration rules.

The current vehicle drawing is a functional schematic, not yet a vehicle-specific
Changan UNI-S illustration. Clicking a location selects its matching speaker
row; acoustic controls are currently visible in the configuration table.
A dedicated speaker inspector and a curated target-curve library remain follow-up
UI work. The curve editor requires explicit user-entered points and does not
silently assign a generic target.

## TXT target-curve format

The project wizard accepts a user-supplied `.txt` file. Each data row contains exactly two columns:

1. Frequency in Hz.
2. Target level in dB.

Example:

```text
# Frequency_Hz Level_dB
20  12.0
31.5 10.0
50  8.0
100 5.0
1000 0.0
10000 1.0
20000 2.0
```

Columns may be separated by spaces, tabs, commas, semicolons or colons. A single header row is accepted; blank lines and lines beginning with `#` or `//` are ignored. Frequencies must be finite, positive and strictly increasing. Levels must be finite and within ±100 dB. At least two valid data points are required. The importer does not sort, interpolate, smooth or silently repair the supplied curve. The validated numeric curve is stored in the project archive, so the original TXT file is not required when reopening the project.