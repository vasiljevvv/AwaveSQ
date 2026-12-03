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
