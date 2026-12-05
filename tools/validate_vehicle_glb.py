"""Validate a prepared, self-contained glTF 2.0 binary vehicle asset."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
COMPRESSED_EXTENSIONS = {"EXT_meshopt_compression", "KHR_texture_basisu"}


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes | None]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError("GLB is too small to contain a valid header and JSON chunk.")
    magic, version, declared_length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or declared_length != len(data):
        raise ValueError("Invalid GLB magic, version, or declared file length.")

    offset = 12
    json_document: dict[str, Any] | None = None
    binary_chunk: bytes | None = None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated GLB chunk header.")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        end = offset + chunk_length
        if end > len(data):
            raise ValueError("GLB chunk extends beyond the declared file length.")
        chunk = data[offset:end]
        offset = end
        if chunk_type == JSON_CHUNK:
            if json_document is not None or binary_chunk is not None:
                raise ValueError("GLB JSON chunk is duplicated or out of order.")
            json_document = json.loads(chunk.decode("utf-8").rstrip(" \\0"))
        elif chunk_type == BIN_CHUNK:
            if binary_chunk is not None:
                raise ValueError("GLB contains multiple binary chunks.")
            binary_chunk = chunk
    if json_document is None:
        raise ValueError("GLB has no JSON chunk.")
    return json_document, binary_chunk


def inspect(path: Path) -> dict[str, object]:
    document, binary_chunk = _read_glb(path)
    if document.get("asset", {}).get("version") != "2.0":
        raise ValueError("Asset does not declare glTF 2.0.")

    meshes = document.get("meshes", [])
    if not meshes:
        raise ValueError("Vehicle GLB contains no meshes.")
    primitives = [primitive for mesh in meshes for primitive in mesh.get("primitives", [])]
    if not primitives:
        raise ValueError("Vehicle GLB contains no mesh primitives.")

    accessors = document.get("accessors", [])
    position_accessors = []
    for primitive in primitives:
        attributes = primitive.get("attributes", {})
        if "POSITION" not in attributes:
            raise ValueError("A vehicle mesh primitive has no POSITION attribute.")
        accessor_index = attributes["POSITION"]
        if not isinstance(accessor_index, int) or not 0 <= accessor_index < len(accessors):
            raise ValueError("A vehicle POSITION attribute references an invalid accessor.")
        accessor = accessors[accessor_index]
        if accessor.get("type") != "VEC3" or accessor.get("count", 0) <= 0:
            raise ValueError("A vehicle POSITION accessor must contain non-empty VEC3 data.")
        if len(accessor.get("min", [])) != 3 or len(accessor.get("max", [])) != 3:
            raise ValueError("A vehicle POSITION accessor must declare 3D bounds.")
        position_accessors.append(accessor)

    extensions = set(document.get("extensionsUsed", [])) | set(document.get("extensionsRequired", []))
    unsupported_compression = COMPRESSED_EXTENSIONS & extensions
    if unsupported_compression:
        raise ValueError(
            f"Unexpanded compression extensions remain: {sorted(unsupported_compression)}"
        )

    external = [
        item.get("uri")
        for group in ("buffers", "images")
        for item in document.get(group, [])
        if item.get("uri", "").startswith(("http://", "https://", "file:"))
    ]
    if external:
        raise ValueError(f"Vehicle GLB references external resources: {external}")

    buffers = document.get("buffers", [])
    if buffers:
        if len(buffers) != 1 or buffers[0].get("uri") is not None:
            raise ValueError("Runtime vehicle GLB must use one embedded binary buffer.")
        if binary_chunk is None or buffers[0].get("byteLength", 0) > len(binary_chunk):
            raise ValueError("Embedded GLB binary buffer is missing or truncated.")
    elif binary_chunk is not None:
        raise ValueError("GLB has a binary chunk but no buffer declaration.")

    minima = [min(accessor["min"][axis] for accessor in position_accessors) for axis in range(3)]
    maxima = [max(accessor["max"][axis] for accessor in position_accessors) for axis in range(3)]
    extents = [round(maxima[axis] - minima[axis], 4) for axis in range(3)]
    if any(value <= 0 for value in extents):
        raise ValueError(f"Vehicle geometry has a zero or negative extent: {extents}")

    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "mesh_count": len(meshes),
        "primitive_count": len(primitives),
        "material_count": len(document.get("materials", [])),
        "texture_count": len(document.get("textures", [])),
        "position_accessor_count": len(position_accessors),
        "bounds_min": [round(value, 4) for value in minima],
        "bounds_max": [round(value, 4) for value in maxima],
        "bounds_extent": extents,
        "extensions_used": sorted(extensions),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.input)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
