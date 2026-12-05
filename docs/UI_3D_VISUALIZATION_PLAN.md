# Qt Quick 3D vehicle visualization plan

## Decision

Keep PySide6 as the Windows desktop application shell, but move the vehicle visualization and the future DSP configuration surface to Qt Quick / QML. Use Qt Quick 3D for the vehicle scene. Do not extend the existing procedural QPainter vehicle renderer.

The domain, measurement, analysis, AutoEQ, project storage, and audio-device layers remain independent of Qt and QML. QML is a presentation layer only; it must not calculate acoustic results or own DSP configuration invariants.

## Zero-cost asset policy

No paid models, libraries, services, contractors, or asset purchases are permitted. The vehicle visualization will be generated in-house with Blender's Python API and original parametric geometry. Public reference photographs and dimensions may guide proportions, but third-party meshes will not be purchased or silently incorporated.

The initial generator creates an editable SUV cabin concept with exterior panels, glazing, wheels, dashboard, seats, door cards, speaker grilles, and named speaker-anchor empties. It exports GLB for Qt Quick 3D. This first generated asset is explicitly a **UNI-S-inspired concept**, not a factory-accurate Changan UNI-S reconstruction or OEM CAD model. Styling and dimensions must be refined against free reference material before calling it a faithful representation.

Run from the repository root with Blender installed:

```powershell
blender --background --python tools/generate_vehicle_scene.py -- --output assets/vehicle/changan_uni_s_concept.glb
```

The generated binary is a build artifact and is not committed by default. This keeps the repository source-controlled and avoids adding an unreviewed large binary.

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
3. Generate the first free GLB asset with the Blender script; inspect it in Blender and Qt Quick 3D.
4. Refine proportions, materials, interior geometry, and speaker anchor positions against freely available UNI-S references.
5. Integrate the scene into the DSP configuration dialog and connect selection to the existing speaker editor.
6. Retire the QPainter vehicle renderer only after functional parity and visual review.

## Current prototype boundary

The QML scene contract, Python widget adapter, Blender generator, and static generator-contract tests are present in this branch. The first generated GLB has now been rendered and visually inspected. It is a recognizable but still primitive, blocky concept model; it does not yet meet the intended visual quality for the production interface. The scene is not yet integrated into the production DSP dialog. The model must not be presented as an exact OEM UNI-S reconstruction.


### Headless Windows asset validation

The Windows asset job runs only for commits marked `[build-vehicle]` (or manual workflow dispatch). It exports the GLB and renders the PNG preview with Blender Cycles on CPU so hosted Windows runners do not require a WGL/OpenGL display context. The generated GLB is exported before the optional preview render.
