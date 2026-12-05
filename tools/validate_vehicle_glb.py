"""Validate a prepared, self-contained glTF 2.0 binary vehicle asset."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A


def inspect(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError("GLB is too small to contain a valid header and JSON chunk.")
    magic, version, declared_length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or declared_length != len(data):
        raise ValueError("Invalid GLB magic, version, or declared file length.")
    json_length, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK or 20 + json_length > len(data):
        raise ValueError("GLB does not begin with a valid JSON chunk.")
    document = json.loads(data[20 : 20 + json_length].decode("utf-8").rstrip(" \\0"))
    meshes = document.get("meshes", [])
    if not meshes:
        raise ValueError("Vehicle GLB contains no meshes.")
    primitives = [primitive for mesh in meshes for primitive in mesh.get("primitives", [])]
    if not primitives or any("POSITION" not in p.get("attributes", {}) for p in primitives):
        raise ValueError("Vehicle GLB has no valid POSITION attributes.")
    extensions = set(document.get("extensionsUsed", [])) | set(document.get("extensionsRequired", []))
    unsupported_compression = {"EXT_meshopt_compression", "KHR_texture_basisu"} & extensions
    if unsupported_compression:
        raise ValueError(f"Unexpanded compression extensions remain: {sorted(unsupported_compression)}")
    external = [
        item.get("uri")
        for group in ("buffers", "images")
        for item in document.get(group, [])
        if item.get("uri", "").startswith(("http://", "https://", "file:"))
    ]
    if external:
        raise ValueError(f"Vehicle GLB references external resources: {external}")
    position_accessors = [
        document["accessors"][primitive["attributes"]["POSITION"]]
        for primitive in primitives
    ]
    return {
        "file": path.name,
        "bytes": len(data),
        "mesh_count": len(meshes),
        "primitive_count": len(primitives),
        "material_count": len(document.get("materials", [])),
        "texture_count": len(document.get("textures", [])),
        "position_accessor_count": len(position_accessors),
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
