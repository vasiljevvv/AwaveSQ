# Ready-made vehicle model integration

## Decision

Use the pinned, free CC0 Mid-Size SUV GLB from tevy as the first vehicle visualization asset. Its published bounding dimensions are 4.65 m long, 2.14 m wide, and 1.70 m high (the width may include the mirrors; it is not treated as a body-width measurement), close to the Changan UNI-S envelope. It is an unbranded generic crossover, not an exact UNI-S replica or OEM CAD model.

Source: https://tevy.dev/models/suv
Pinned asset: https://tevy.dev/models/suv/v1/lod0.glb
License: CC0 1.0.

## Runtime integration

- Keep PySide6 as the Windows desktop shell and QML/Qt Quick 3D as the presentation layer.
- Load the original GLB with Qt Quick 3D AssetUtils RuntimeLoader.
- Do not use Blender to import, re-export, regenerate, or cosmetically remodel the donor.
- Do not generate a procedural replacement body.
- Only adjust scene framing, uniform scale if required, and speaker marker positions.
- Keep measurement, DSP, AutoEQ, project storage, and audio-device logic independent of QML.

RuntimeLoader supports glTF 2.0 in both GLB and GLTF forms from Qt 6.2 onward. The initial runtime path intentionally avoids a Blender/Balsam conversion pipeline.

## Asset preparation

The Windows CI asset job downloads the pinned GLB, decodes Meshopt and Basis KTX2 extensions with glTF Transform and Khronos KTX tools, validates the resulting GLB structure, and uploads the original ready-made vehicle asset as a build artifact. It does not import the vehicle into Blender.

## Acceptance checks

1. GLB header, JSON chunk, meshes, positions, materials, and embedded resources validate.
2. Meshopt and Basis KTX2 compression extensions are absent after preparation.
3. Qt Quick 3D RuntimeLoader reports Success on Windows 11.
4. The vehicle renders with visible body, glazing, wheels, and trim.
5. Speaker markers remain independently selectable.
6. No claim is made that the generic donor is a factory-accurate Changan UNI-S model.
