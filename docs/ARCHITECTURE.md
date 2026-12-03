# AwaveSQ 2.0 — architecture

## Dependency direction

`domain` is the innermost layer. It contains immutable, unit-explicit models and validation rules and depends only on the Python standard library.

`core` contains deterministic numerical algorithms. It may depend on numerical libraries such as NumPy and SciPy, but not on UI frameworks, audio devices, storage or operating-system services.

`application` coordinates use cases through typed inputs/outputs and ports. It must not import UI frameworks or concrete hardware adapters.

`infrastructure` implements ports for audio devices, microphone calibration, project storage, DSP exchange and external file formats.

`ui` is a replaceable presentation adapter. It collects user input, invokes application use cases and renders returned data. It does not own calculations or measurement state.

## Rules

1. A calculation is migrated only with characterization tests and numerical comparison against the legacy implementation.
2. Refactoring must not silently change formulas, defaults, measurement levels or DSP parameters.
3. Units are explicit in field names and documented at API boundaries.
4. Core and domain tests must run without Qt or physical audio hardware.
5. Hardware tests are separate from CI and must be performed with real interfaces and microphones.
6. No installer is produced until the architecture, tests and Windows packaging have passed audit.

## Current implementation boundary

The initial foundation includes immutable measurement settings, an audio-capture protocol, the pure MMM stimulus/analysis functions, and the numerical calibration-curve model. Audio recording, calibration-file loading, Sweep, AutoEQ and the graphical interface are not implemented yet. MMM numerical characterization tests have been added, but CI has not yet reported a run for this branch.
