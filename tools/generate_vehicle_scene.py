"""Generate a free, parametric Changan UNI-S-inspired cabin scene in Blender.

Run with:
    blender --background --python tools/generate_vehicle_scene.py -- --output assets/vehicle/changan_uni_s_concept.glb

This is an original visualization asset, not an OEM CAD reconstruction. Dimensions
and styling are editable parameters; speaker anchors are exported as named empties.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


# Changan UNI-S published body dimensions, metres. Coordinates: X=longitudinal,
# Y=width (driver is -Y), Z=height. Mirrors are excluded from body width.
LENGTH = 4.515
WIDTH = 1.865
HEIGHT = 1.680
WHEELBASE = 2.656


def material(name: str, color: tuple[float, float, float, float], metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


PAINT = material("Deep graphite metallic paint", (0.055, 0.080, 0.105, 1), 0.62, 0.27)
GLASS = material("Smoked automotive glass", (0.018, 0.035, 0.05, 1), 0.35, 0.12)
TRIM = material("Satin black trim", (0.012, 0.016, 0.021, 1), 0.18, 0.32)
RUBBER = material("Tyre rubber", (0.012, 0.013, 0.014, 1), 0, 0.82)
ALLOY = material("Brushed alloy", (0.38, 0.42, 0.46, 1), 0.82, 0.22)
LEATHER = material("Cabin leather", (0.055, 0.043, 0.036, 1), 0.05, 0.48)
DASH = material("Dashboard soft touch", (0.025, 0.03, 0.035, 1), 0.08, 0.42)
ACCENT = material("Interior metal accents", (0.22, 0.25, 0.28, 1), 0.75, 0.26)
SPEAKER = material("Speaker grille", (0.10, 0.12, 0.14, 1), 0.55, 0.38)


def finish(obj, mat, bevel=0.0):
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Soft manufactured edges", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        obj.modifiers.new("Weighted corner normals", "WEIGHTED_NORMAL")
    return obj


def cube(name, loc, scale, mat, bevel=0.03, rotation=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if rotation:
        obj.rotation_euler = rotation
    return finish(obj, mat, bevel)


def cylinder(name, loc, radius, depth, mat, rotation=None, vertices=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.object
    obj.name = name
    if rotation:
        obj.rotation_euler = rotation
    return finish(obj, mat, 0.012)


def uv_sphere(name, loc, scale, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, mat)


def mesh_panel(name, vertices, faces, mat, thickness=0.018, bevel=0.012):
    """Build a smooth, thin quad-based automotive panel from explicit control points."""
    mesh = bpy.data.meshes.new(f"{name} mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    if thickness:
        solid = obj.modifiers.new("Panel return", "SOLIDIFY")
        solid.thickness = thickness
    if bevel:
        edge = obj.modifiers.new("Panel edge radius", "BEVEL")
        edge.width = bevel
        edge.segments = 3
    obj.modifiers.new("Panel weighted normals", "WEIGHTED_NORMAL")
    return obj


def beam(name, a, b, radius, mat):
    direction = Vector(b) - Vector(a)
    midpoint = (Vector(a) + Vector(b)) / 2
    obj = cylinder(name, midpoint, radius, direction.length, mat, vertices=24)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    return obj


def speaker_anchor(name, loc, label):
    empty = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(empty)
    empty.location = loc
    empty.empty_display_type = "SPHERE"
    empty.empty_display_size = 0.045
    empty["speaker_id"] = name
    empty["label"] = label
    return empty


def lofted_body_shell():
    """Build a continuous, smoothly shaded SUV body/cabin from closed section rings.

    Each section is described by semantic landmarks (underfloor, sill, shoulder,
    beltline, side-glass top, roof shoulder and roof crown). This avoids the
    crossed/interpolated coordinates that caused the previous shell to collapse.
    """
    # x, body half-width, lower edge, shoulder, beltline, cabin half-width, roof
    stations = [
        (2.255, 0.69, 0.47, 0.79, 0.98, 0.61, 1.08),
        (2.08, 0.76, 0.475, 0.86, 1.015, 0.645, 1.235),
        (1.90, 0.80, 0.48, 0.91, 1.05, 0.68, 1.38),
        (1.68, 0.84, 0.485, 0.96, 1.075, 0.705, 1.505),
        (1.42, 0.87, 0.49, 1.01, 1.09, 0.72, 1.61),
        (0.92, 0.91, 0.50, 1.07, 1.12, 0.75, 1.665),
        (0.20, 0.93, 0.50, 1.08, 1.12, 0.76, 1.665),
        (-0.52, 0.91, 0.51, 1.06, 1.10, 0.74, 1.63),
        (-1.12, 0.86, 0.52, 1.02, 1.07, 0.70, 1.52),
        (-1.42, 0.82, 0.53, 1.00, 1.045, 0.675, 1.36),
        (-1.62, 0.79, 0.54, 0.98, 1.02, 0.66, 1.22),
        (-1.90, 0.75, 0.56, 0.91, 0.98, 0.625, 1.095),
        (-2.255, 0.69, 0.58, 0.82, 0.91, 0.59, 0.98),
    ]

    # Positive-Y side, from the underfloor centre to the roof centre.
    # Fractions are intentionally independent of vertical position.
    profile = (
        (0.00, 0.00),   # underfloor centre
        (0.78, 0.025),  # lower sill
        (0.98, 0.20),   # lower body shoulder
        (1.00, 0.76),   # outer shoulder
        (0.985, 1.00),  # beltline
        (1.00, 1.00),   # glass upper edge, cabin side
        (0.88, 1.00),   # roof shoulder
        (0.00, 1.00),   # roof crown
    )
    # Avoid duplicated centreline vertices while closing the perimeter.
    ring = [(1, p) for p in profile] + [(-1, p) for p in reversed(profile[1:-1])]
    ring_size = len(ring)
    vertices = []

    for x, body_width, bottom, shoulder, belt, cabin_width, roof in stations:
        for side, (width_fraction, height_fraction) in ring:
            if height_fraction == 0.0:
                y = side * width_fraction * body_width
                z = bottom + 0.015
            elif width_fraction == 0.0:
                y = 0.0
                z = roof
            elif width_fraction <= 0.78:
                y = side * width_fraction * body_width
                z = bottom + height_fraction * (shoulder - bottom)
            else:
                # The side transitions continuously from the broad body to
                # the narrower greenhouse, with a slight shoulder roll.
                t = (width_fraction - 0.78) / 0.22
                body_y = width_fraction * body_width
                cabin_y = width_fraction * cabin_width
                y = side * (body_y * (1.0 - t) + cabin_y * t)
                z = bottom + height_fraction * (belt - bottom)
                if width_fraction >= 0.985:
                    z = belt
                if width_fraction == 1.0:
                    z = belt - 0.015
            vertices.append((x, y, z))

    faces = []
    for station_index in range(len(stations) - 1):
        for point_index in range(ring_size):
            a = station_index * ring_size + point_index
            b = station_index * ring_size + (point_index + 1) % ring_size
            c = (station_index + 1) * ring_size + (point_index + 1) % ring_size
            d = (station_index + 1) * ring_size + point_index
            faces.append((a, b, c, d))
    faces.append(tuple(range(ring_size - 1, -1, -1)))
    last = (len(stations) - 1) * ring_size
    faces.append(tuple(last + i for i in range(ring_size)))

    mesh = bpy.data.meshes.new("Unified SUV body and cabin shell")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(PAINT)
    mesh.materials.append(GLASS)
    mesh.update()

    # Glass band: beltline-to-window-top quad strip on both sides.
    glass_segments = {4, 9}
    for polygon in mesh.polygons:
        if polygon.index < (len(stations) - 1) * ring_size:
            if polygon.index % ring_size in glass_segments:
                polygon.material_index = 1
        polygon.use_smooth = True

    obj = bpy.data.objects.new("Unified sculpted body and cabin", mesh)
    bpy.context.collection.objects.link(obj)
    # Subdivision rounds the section transitions without introducing separate
    # floating door skins or disconnected cabin panels.
    smooth = obj.modifiers.new("Continuous automotive surface", "SUBSURF")
    smooth.subdivision_type = "CATMULL_CLARK"
    smooth.levels = 2
    smooth.render_levels = 2
    obj.modifiers.new("Body weighted normals", "WEIGHTED_NORMAL")
    return obj

def build_body():
    # The body, cabin sides and roof are one continuous lofted shell.
    lofted_body_shell()
    # Front and rear glass are shaped surfaces that meet the continuous shell.
    mesh_panel("Swept panoramic windshield", [
        (1.90, -0.68, 1.385), (1.90, 0.68, 1.385),
        (2.245, 0.59, 1.005), (2.245, -0.59, 1.005),
    ], [(0, 1, 2, 3)], GLASS, 0.012, 0.012)
    mesh_panel("Sloping rear hatch glass", [
        (-1.62, -0.65, 1.225), (-1.62, 0.65, 1.225),
        (-2.20, 0.59, 0.985), (-2.20, -0.59, 0.985),
    ], [(0, 1, 2, 3)], GLASS, 0.012, 0.012)

    # Wheel arch lips, handles and subtle shut-line accents.
    for x in (-WHEELBASE / 2, WHEELBASE / 2):
        for side in (-1, 1):
            bpy.ops.mesh.primitive_torus_add(
                major_segments=64, minor_segments=12, location=(x, side * 0.895, 0.50),
                major_radius=0.385, minor_radius=0.025, rotation=(math.pi / 2, 0, 0),
            )
            finish(bpy.context.object, TRIM)
            bpy.context.object.name = "Integrated wheel arch trim"
    for side in (-1, 1):
        beam("Front door shut line", (0.28, side * 0.914, 0.64), (0.28, side * 0.914, 1.08), 0.008, TRIM)
        beam("Rear door shut line", (-0.98, side * 0.88, 0.64), (-0.98, side * 0.88, 1.07), 0.008, TRIM)
        cube("Flush door handle", (-0.08, side * 0.925, 1.075), (0.17, 0.025, 0.032), ACCENT, 0.014)
        beam("Lower sill trim", (0.95, side * 0.90, 0.50), (-1.50, side * 0.85, 0.52), 0.025, TRIM)
        beam("Roof rail", (0.75, side * 0.60, 1.66), (-0.90, side * 0.57, 1.58), 0.014, ACCENT)
    # Fascias are kept separate from the primary body volume.
    cube("Front grille", (2.235, 0, 0.77), (0.035, 1.02, 0.23), TRIM, 0.06)
    cube("Front lower intake", (2.245, 0, 0.55), (0.04, 1.18, 0.11), TRIM, 0.035)
    for side in (-1, 1):
        cube("LED headlamp", (2.205, side * 0.62, 0.94), (0.04, 0.37, 0.085), ACCENT, 0.03)
        cube("Rear light bar", (-2.205, 0, 0.90), (0.035, 1.20, 0.09), ACCENT, 0.035)
        cube("Mirror housing", (0.82, side * 0.96, 1.18), (0.20, 0.16, 0.12), PAINT, 0.05)


def build_wheels():
    for x in (-WHEELBASE / 2, WHEELBASE / 2):
        for side in (-1, 1):
            y = side * 0.82
            cylinder("Tyre", (x, y, 0.49), 0.36, 0.20, RUBBER, (math.pi / 2, 0, 0))
            cylinder("Alloy rim", (x, y + side * 0.105, 0.49), 0.235, 0.018, ALLOY, (math.pi / 2, 0, 0))
            cylinder("Wheel hub", (x, y + side * 0.119, 0.49), 0.065, 0.025, TRIM, (math.pi / 2, 0, 0))
            for spoke in range(5):
                angle = spoke * math.tau / 5
                beam("Alloy spoke",
                     (x, y + side * 0.125, 0.49),
                     (x + math.sin(angle) * 0.20, y + side * 0.125, 0.49 + math.cos(angle) * 0.20),
                     0.018, ALLOY)


def build_cabin():
    # Floor and central tunnel.
    cube("Cabin floor", (-0.05, 0, 0.69), (3.30, 1.42, 0.10), TRIM, 0.04)
    cube("Centre tunnel", (0.05, 0, 0.80), (1.12, 0.24, 0.20), LEATHER, 0.07)
    cube("Dashboard", (0.83, 0, 1.00), (0.27, 1.48, 0.32), DASH, 0.10)
    cube("Instrument display", (0.67, -0.38, 1.18), (0.035, 0.52, 0.20), GLASS, 0.025)
    cube("Infotainment display", (0.67, 0.28, 1.18), (0.035, 0.48, 0.22), GLASS, 0.025)
    cube("Centre console", (0.08, 0, 0.94), (0.70, 0.32, 0.13), LEATHER, 0.05)
    cube("Armrest", (-0.35, 0, 0.91), (0.42, 0.32, 0.13), LEATHER, 0.06)

    # Front seats: cushions, backs, headrests, bolsters.
    for side in (-1, 1):
        y = side * 0.39
        cube("Front seat cushion", (0.02, y, 0.91), (0.72, 0.62, 0.18), LEATHER, 0.10)
        cube("Front seat back", (-0.31, y, 1.20), (0.20, 0.62, 0.62), LEATHER, 0.09, (0, -0.10, 0))
        cube("Front headrest", (-0.36, y, 1.56), (0.20, 0.32, 0.22), LEATHER, 0.08)
        cube("Rear seat cushion", (-1.18, side * 0.36, 0.91), (0.62, 0.61, 0.16), LEATHER, 0.08)
        cube("Rear seat back", (-1.48, side * 0.36, 1.17), (0.18, 0.61, 0.48), LEATHER, 0.07)

    # Steering wheel and gear selector.
    cylinder("Steering wheel rim", (0.48, -0.40, 1.16), 0.19, 0.035, TRIM, (math.pi / 2, 0, 0))
    cylinder("Steering hub", (0.48, -0.42, 1.16), 0.055, 0.05, ACCENT, (math.pi / 2, 0, 0))
    beam("Steering spoke", (0.48, -0.44, 1.16), (0.48, -0.44, 1.32), 0.018, ACCENT)
    cube("Gear selector", (0.12, 0.02, 1.08), (0.12, 0.10, 0.19), ACCENT, 0.035)

    # Door cards and visible speaker grilles.
    for side in (-1, 1):
        for x in (0.35, -0.93):
            cube("Door inner card", (x, side * 0.70, 0.91), (0.92, 0.055, 0.34), LEATHER, 0.07)
            cube("Door trim insert", (x, side * 0.735, 1.00), (0.52, 0.018, 0.055), ACCENT, 0.02)
        for x, z, radius in ((0.50, 0.78, 0.095), (-0.82, 0.78, 0.085)):
            cylinder("Door speaker grille", (x, side * 0.745, z), radius, 0.018, SPEAKER, (math.pi / 2, 0, 0))
        # Dashboard corner tweeter positions.
        cylinder("A-pillar tweeter grille", (0.84, side * 0.62, 1.25), 0.048, 0.015, SPEAKER)


def add_speaker_anchors():
    # Coordinates are deliberately explicit and named for application mapping.
    anchors = [
        ("front_left_tweeter", (0.78, -0.61, 1.27), "Front left tweeter / pillar"),
        ("front_right_tweeter", (0.78, 0.61, 1.27), "Front right tweeter / pillar"),
        ("front_left_midbass", (0.50, -0.78, 0.78), "Front left door midbass"),
        ("front_right_midbass", (0.50, 0.78, 0.78), "Front right door midbass"),
        ("rear_left", (-0.82, -0.78, 0.78), "Rear left door"),
        ("rear_right", (-0.82, 0.78, 0.78), "Rear right door"),
        ("subwoofer", (-1.78, 0.0, 0.78), "Trunk subwoofer"),
    ]
    for name, position, label in anchors:
        speaker_anchor(name, position, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets/vehicle/changan_uni_s_concept.glb")
    parser.add_argument("--preview", help="Optional rendered PNG preview path")
    args, _ = parser.parse_known_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    build_body()
    build_wheels()
    build_cabin()
    add_speaker_anchors()
    # Ground plane and studio lighting make the asset usable in a preview renderer.
    cube("Display plinth", (0, 0, 0.07), (5.2, 2.5, 0.10), TRIM, 0.04)
    bpy.ops.object.light_add(type="AREA", location=(3.5, -4.0, 5.0))
    bpy.context.object.data.energy = 1500
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = 5
    bpy.ops.object.light_add(type="AREA", location=(-3.0, 2.5, 3.8))
    bpy.context.object.data.energy = 1100
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = 4
    bpy.ops.object.light_add(type="AREA", location=(0.5, 4.0, 2.8))
    bpy.context.object.data.energy = 700
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = 3
    bpy.ops.object.camera_add(location=(5.4, -7.0, 4.0))
    camera = bpy.context.object
    camera.rotation_euler = (Vector((0, 0, 0.9)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = 52
    bpy.context.scene.camera = camera

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output),
        export_format="GLB",
        export_apply=True,
        export_animations=False,
        export_cameras=True,
        export_lights=True,
    )
    print(f"Exported original parametric cabin visualization: {output}")

    if args.preview:
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 32
        scene.render.resolution_x = 1600
        scene.render.resolution_y = 1000
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.world.color = (0.025, 0.035, 0.05)
        preview_path = Path(args.preview).resolve()
        preview_path.parent.mkdir(parents=True, exist_ok=True)

        # A three-quarter hero view plus orthographic-like side and rear views
        # make geometry defects visible instead of hiding them in one angle.
        views = (
            ("", (5.4, -7.0, 4.0), 52),
            ("_side", (0.0, -8.5, 2.25), 58),
            ("_rear", (-7.0, -5.8, 3.3), 52),
        )
        for suffix, location, lens in views:
            camera.location = location
            camera.rotation_euler = (Vector((0, 0, 0.9)) - camera.location).to_track_quat("-Z", "Y").to_euler()
            camera.data.lens = lens
            scene.render.filepath = str(preview_path.with_name(preview_path.stem + suffix + preview_path.suffix))
            bpy.ops.render.render(write_still=True)
            print(f"Rendered vehicle {suffix or 'hero'} preview: {scene.render.filepath}")



if __name__ == "__main__":
    main()
