from __future__ import annotations

import json
import struct
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = spec_from_file_location("awavesq_vehicle_glb_validator", ROOT / "tools" / "validate_vehicle_glb.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Could not load the repository GLB validator.")
_VALIDATOR = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VALIDATOR)
inspect = _VALIDATOR.inspect


def make_glb(document: dict, binary: bytes = b"") -> bytes:
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((4 - len(encoded) % 4) % 4)
    chunks = struct.pack("<II", len(encoded), 0x4E4F534A) + encoded
    if binary:
        binary += b"\x00" * ((4 - len(binary) % 4) % 4)
        chunks += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<III", 0x46546C67, 2, 12 + len(chunks)) + chunks


def minimal_document() -> dict:
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 12}],
        "bufferViews": [{"buffer": 0, "byteLength": 12}],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": 1,
            "type": "VEC3",
            "min": [-1.0, 0.0, -2.0],
            "max": [1.0, 1.0, 2.0],
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
    }


def test_validator_accepts_embedded_glb_with_mesh_geometry(tmp_path: Path) -> None:
    path = tmp_path / "vehicle.glb"
    path.write_bytes(make_glb(minimal_document(), b"\x00" * 12))

    report = inspect(path)

    assert report["mesh_count"] == 1
    assert report["primitive_count"] == 1
    assert report["bounds_extent"] == [2.0, 1.0, 4.0]



def test_validator_applies_quantization_and_node_transform(tmp_path: Path) -> None:
    document = minimal_document()
    document["accessors"][0].update({
        "componentType": 5122,
        "normalized": True,
        "min": [-32767, -32767, -32767],
        "max": [32767, 32767, 32767],
    })
    document["nodes"][0].update({
        "translation": [1.0, 2.0, 3.0],
        "scale": [2.0, 3.0, 4.0],
    })
    path = tmp_path / "quantized.glb"
    path.write_bytes(make_glb(document, b"\\x00" * 12))

    report = inspect(path)

    assert report["bounds_min"] == [-1.0, -1.0, -1.0]
    assert report["bounds_max"] == [3.0, 5.0, 7.0]
    assert report["bounds_extent"] == [4.0, 6.0, 8.0]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda doc: doc.update({"extensionsRequired": ["EXT_meshopt_compression"]}),
         "Unexpanded compression"),
        (lambda doc: doc["meshes"][0]["primitives"][0]["attributes"].update({"POSITION": 8}),
         "invalid accessor"),
        (lambda doc: doc["accessors"][0].pop("max"),
         "declare 3D bounds"),
    ],
)
def test_validator_rejects_unsupported_or_malformed_geometry(
    tmp_path: Path, mutate, message: str
) -> None:
    document = minimal_document()
    mutate(document)
    path = tmp_path / "invalid.glb"
    path.write_bytes(make_glb(document, b"\x00" * 12))

    with pytest.raises(ValueError, match=message):
        inspect(path)


def test_validator_rejects_external_resources(tmp_path: Path) -> None:
    document = minimal_document()
    document["buffers"][0]["uri"] = "https://example.invalid/vehicle.bin"
    path = tmp_path / "external.glb"
    path.write_bytes(make_glb(document, b"\x00" * 12))

    with pytest.raises(ValueError, match="external"):
        inspect(path)
