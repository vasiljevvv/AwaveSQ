"""Inspect and render the pinned tevy CC0 SUV donor in Blender.

Usage:
  blender --background --python tools/inspect_vehicle_donor.py -- --input donor.glb --output-dir artifacts/donor
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def look_at(camera: bpy.types.Object, target: Vector) -> None:
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    args = arguments()
    source = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not source.is_file() or source.stat().st_size < 100_000:
        raise RuntimeError(f"Donor GLB is missing or unexpectedly small: {source}")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(source))

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("Imported GLB contains no mesh objects.")

    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    minimum = Vector(v[i] for i in range(3))
    minimum = Vector(min(v[i] for v in corners) for i in range(3))
    maximum = Vector(max(v[i] for v in corners) for i in range(3))
    dimensions = maximum - minimum
    center = (minimum + maximum) * 0.5
    if min(dimensions) <= 0:
        raise RuntimeError(f"Invalid donor bounds: {tuple(dimensions)}")

    report = {
        "source": source.name,
        "source_bytes": source.stat().st_size,
        "mesh_objects": len(meshes),
        "vertices": sum(len(obj.data.vertices) for obj in meshes),
        "triangles": sum(sum(max(len(poly.vertices) - 2, 0) for poly in obj.data.polygons) for obj in meshes),
        "materials": sorted({mat.name for obj in meshes for mat in obj.data.materials if mat}),
        "dimensions_xyz_m": [round(float(v), 4) for v in dimensions],
        "objects": [
            {
                "name": obj.name,
                "vertices": len(obj.data.vertices),
                "polygons": len(obj.data.polygons),
                "materials": [mat.name if mat else None for mat in obj.data.materials],
            }
            for obj in meshes
        ],
    }
    (output_dir / "donor_inspection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"

    world = scene.world or bpy.data.worlds.new("Donor Studio World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.12, 0.14, 0.18, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45

    def area_light(name: str, location: Vector, energy: float, size: float) -> None:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = location
        look_at(obj, center)

    extent = max(float(dimensions.x), float(dimensions.y), float(dimensions.z))
    area_light("Key", center + Vector((extent * 1.1, -extent * 1.3, extent * 1.4)), 1800, extent)
    area_light("Fill", center + Vector((-extent, -extent * 0.6, extent * 0.7)), 1100, extent * 0.9)
    area_light("Rim", center + Vector((-extent * 0.4, extent * 1.2, extent * 1.3)), 2200, extent * 0.8)

    camera_data = bpy.data.cameras.new("Donor Inspection Camera")
    camera = bpy.data.objects.new("Donor Inspection Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = extent * 1.55
    camera.data.lens = 50

    views = {
        "front_three_quarter": Vector((extent * 1.35, -extent * 1.65, extent * 0.95)),
        "rear_three_quarter": Vector((-extent * 1.35, -extent * 1.65, extent * 0.95)),
        "side": Vector((0, -extent * 2.4, extent * 0.55)),
        "front": Vector((extent * 2.4, 0, extent * 0.45)),
    }
    for name, offset in views.items():
        camera.location = center + offset
        look_at(camera, center)
        camera.data.ortho_scale = max(float(dimensions.x), float(dimensions.z)) * (
            1.45 if name == "side" else 1.65
        )
        scene.render.filepath = str(output_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)

    print("DONOR_INSPECTION=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
