# Qt Quick 3D vehicle visualization plan

## Decision

Keep PySide6 as the Windows desktop application shell, but move the vehicle visualization and the future DSP configuration surface to Qt Quick / QML. Use Qt Quick 3D for the vehicle scene. Do not extend the existing procedural QPainter vehicle renderer.

The domain, measurement, analysis, AutoEQ, project storage, and audio-device layers remain independent of Qt and QML. QML is a presentation layer only; it must not calculate acoustic results or own DSP configuration invariants.

## Asset policy

The scene accepts a local GLB/GLTF vehicle asset. The application must not substitute a generic car, a low-poly approximation, or a fabricated Changan body and present it as a UNI-S model.

Before selecting an asset, verify:
- exact or demonstrably equivalent Changan UNI-S / CS55 Plus body generation;
- exterior and interior geometry appropriate for the speaker map;
- usable scale, origin, orientation, and material assignments;
- redistribution and commercial-use license;
- source and license attribution retained in the repository.

Speaker anchor coordinates are asset-specific. They must be calibrated against the selected mesh rather than guessed from the old QPainter projection.

## Interaction contract

- A speaker is a selectable 3D object/anchor with a stable domain speaker ID.
- Selecting an anchor emits an ID to the Python presentation adapter.
- Python opens the existing single-speaker editor and remains responsible for validation and persistence.
- Selected and occupied channel states are reflected back into the scene.
- The subwoofer may reserve two DSP channels; all channel collision checks remain in the domain/application layer.
- No separate channel-assignment table is introduced.

## Incremental migration

1. Add Qt Quick 3D runtime dependencies and a standalone embeddable scene component.
2. Verify QML loading and object picking on Windows 11 CI.
3. Acquire and validate a suitable UNI-S GLB/GLTF asset and its license.
4. Calibrate speaker anchors to the asset; capture real desktop screenshots.
5. Integrate the scene into the DSP configuration dialog and connect selection to the existing speaker editor.
6. Retire the QPainter vehicle renderer only after functional parity and visual review.

## Current prototype boundary

The prototype in this branch contains the QML scene contract and the Python widget adapter. It deliberately shows an explicit “model not assigned” state until a verified asset is supplied. It is not yet integrated into the production DSP dialog, and it does not claim that a Changan UNI-S model has been acquired or validated.
