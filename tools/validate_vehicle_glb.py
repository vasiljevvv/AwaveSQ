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
            json_document = json.loads(chunk.decode("utf-8").rstrip(" "))
        elif chunk_type == BIN_CHUNK:
            if binary_chunk is not None:
                raise ValueError("GLB contains multiple binary chunks.")
            binary_chunk = chunk
    if json_document is None:
        raise ValueError("GLB has no JSON chunk.")
    return json_document, binary_chunk


def _normalized_bounds(accessor: dict[str, Any]) -> tuple[list[float], list[float]]:
    component_type = accessor.get("componentType")
    limits = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
    minimum = [float(value) for value in accessor["min"]]
    maximum = [float(value) for value in accessor["max"]]
    if not accessor.get("normalized"):
        return minimum, maximum
    if component_type not in limits:
        raise ValueError("A normalized POSITION accessor must use an integer component type.")
    divisor = limits[component_type]
    if component_type in (5120, 5122):
        return (
            [max(value / divisor, -1.0) for value in minimum],
            [max(value / divisor, -1.0) for value in maximum],
        )
    return [value / divisor for value in minimum], [value / divisor for value in maximum]


def _multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[row][k] * b[k][column] for k in range(4)) for column in range(4)] for row in range(4)]


def _node_matrix(node: dict[str, Any]) -> list[list[float]]:
    if "matrix" in node:
        values = node["matrix"]
        return [[float(values[column * 4 + row]) for column in range(4)] for row in range(4)]
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    rotation = [
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]
    return [
        [rotation[0][0]*sx, rotation[0][1]*sy, rotation[0][2]*sz, float(tx)],
        [rotation[1][0]*sx, rotation[1][1]*sy, rotation[1][2]*sz, float(ty)],
        [rotation[2][0]*sx, rotation[2][1]*sy, rotation[2][2]*sz, float(tz)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _world_bounds(document: dict[str, Any], mesh_accessors: dict[int, list[tuple[list[float], list[float]]]]) -> tuple[list[float], list[float]]:
    nodes = document.get("nodes", [])
    parents = {child for node in nodes for child in node.get("children", [])}
    scenes = document.get("scenes", [])
    scene_index = document.get("scene", 0)
    roots = scenes[scene_index].get("nodes", []) if scenes and scene_index < len(scenes) else [
        index for index in range(len(nodes)) if index not in parents
    ]
    minima = [float("inf")] * 3
    maxima = [float("-inf")] * 3

    def visit(node_index: int, parent: list[list[float]]) -> None:
        nonlocal minima, maxima
        node = nodes[node_index]
        world = _multiply(parent, _node_matrix(node))
        mesh_index = node.get("mesh")
        if mesh_index is not None:
            for low, high in mesh_accessors.get(mesh_index, []):
                for x in (low[0], high[0]):
                    for y in (low[1], high[1]):
                        for z in (low[2], high[2]):
                            point = [x, y, z, 1.0]
                            transformed = [sum(world[row][column] * point[column] for column in range(4)) for row in range(4)]
                            for axis in range(3):
                                minima[axis] = min(minima[axis], transformed[axis])
                                maxima[axis] = max(maxima[axis], transformed[axis])
        for child in node.get("children", []):
            visit(child, world)

    identity = [[1.0 if row == column else 0.0 for column in range(4)] for row in range(4)]
    for root in roots:
        visit(root, identity)
    if any(value == float("inf") for value in minima):
        raise ValueError("Vehicle meshes are not reachable from the active glTF scene.")
    return minima, maxima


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
    mesh_accessors: dict[int, list[dict[str, Any]]] = {}
    position_accessors = []
    for mesh_index, mesh in enumerate(meshes):
        for primitive in mesh.get("primitives", []):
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
            low, high = _normalized_bounds(accessor)
            mesh_accessors.setdefault(mesh_index, []).append((low, high))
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

    minima, maxima = _world_bounds(document, mesh_accessors)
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
