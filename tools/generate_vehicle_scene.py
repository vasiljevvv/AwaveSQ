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
    """Create a tapered, softly faceted body shell from longitudinal stations."""
    # x, half-width, lower side height, shoulder height
    stations = [
        (-LENGTH / 2, 0.70, 0.55, 0.83),
        (-1.88, 0.86, 0.52, 0.99),
        (-1.20, 0.91, 0.51, 1.04),
        (-0.25, WIDTH / 2, 0.51, 1.06),
        (0.72, 0.89, 0.53, 1.08),
        (1.42, 0.83, 0.55, 1.02),
        (LENGTH / 2, 0.70, 0.60, 0.83),
    ]
    # Cross-section runs from underside, around both flanks, and across the deck.
    section = [
        (0.00, 0.43), (0.72, 0.00), (0.96, 0.12), (1.00, 0.48),
        (0.98, 0.86), (0.88, 1.00), (0.48, 1.035), (0.00, 1.045),
        (-0.48, 1.035), (-0.88, 1.00), (-0.98, 0.86), (-1.00, 0.48),
        (-0.96, 0.12), (-0.72, 0.00),
    ]
    vertices = []
    for x, half_width, bottom_z, shoulder_z in stations:
        for y_factor, z_factor in section:
            z = bottom_z + z_factor * (shoulder_z - bottom_z)
            vertices.append((x, y_factor * half_width, z))
    faces = []
    ring_size = len(section)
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
    mesh = bpy.data.meshes.new("Tapered SUV body shell mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(PAINT)
    mesh.update()
    obj = bpy.data.objects.new("Sculpted lower body shell", mesh)
    bpy.context.collection.objects.link(obj)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    bevel = obj.modifiers.new("Body edge softness", "BEVEL")
    bevel.width = 0.035
    bevel.segments = 3
    obj.modifiers.new("Body weighted normals", "WEIGHTED_NORMAL")
    return obj


def build_body():
    # Tapered original mesh replaces the primitive rectangular body blocks.
    lofted_body_shell()
    # Separate, softly crowned door skins make the side body read as manufactured
    # panels instead of a single uninterrupted block. Their perimeter follows the sill.
    for side in (-1, 1):
        door_y = side * 0.916
        front_door = [
            (0.92, door_y, 1.035), (0.90, door_y, 0.70),
            (0.78, door_y, 0.585), (0.02, door_y, 0.585),
            (-0.035, door_y, 0.70), (-0.035, door_y, 1.035),
        ]
        rear_door = [
            (-0.11, door_y, 1.035), (-0.12, door_y, 0.70),
            (-0.22, door_y, 0.585), (-1.10, door_y, 0.585),
            (-1.19, door_y, 0.70), (-0.91, door_y, 1.035),
        ]
        mesh_panel("Front door outer skin", front_door, [(0, 1, 2, 3, 4, 5)], PAINT, 0.012, 0.018)
        mesh_panel("Rear door outer skin", rear_door, [(0, 1, 2, 3, 4, 5)], PAINT, 0.012, 0.018)
    # Curved hood and rear deck follow the shoulder line instead of floating as blocks.
    hood_rows = [
        [(0.92, -0.78, 1.065), (0.92, -0.43, 1.105), (0.92, 0.0, 1.12), (0.92, 0.43, 1.105), (0.92, 0.78, 1.065)],
        [(1.30, -0.82, 1.08), (1.30, -0.44, 1.12), (1.30, 0.0, 1.135), (1.30, 0.44, 1.12), (1.30, 0.82, 1.08)],
        [(1.75, -0.78, 1.04), (1.75, -0.42, 1.08), (1.75, 0.0, 1.095), (1.75, 0.42, 1.08), (1.75, 0.78, 1.04)],
        [(2.05, -0.68, 0.99), (2.05, -0.38, 1.015), (2.05, 0.0, 1.025), (2.05, 0.38, 1.015), (2.05, 0.68, 0.99)],
    ]
    hood_vertices = [point for row in hood_rows for point in row]
    hood_faces = []
    for row in range(len(hood_rows) - 1):
        for col in range(4):
            a = row * 5 + col
            hood_faces.append((a, a + 1, a + 6, a + 5))
    mesh_panel("Sculpted bonnet", hood_vertices, hood_faces, PAINT, 0.035, 0.025)

    deck_vertices = [
        (-2.05, -0.66, 0.96), (-2.05, -0.33, 1.00), (-2.05, 0.0, 1.01), (-2.05, 0.33, 1.00), (-2.05, 0.66, 0.96),
        (-1.72, -0.78, 1.105), (-1.72, -0.39, 1.13), (-1.72, 0.0, 1.14), (-1.72, 0.39, 1.13), (-1.72, 0.78, 1.105),
        (-1.34, -0.78, 1.10), (-1.34, -0.39, 1.12), (-1.34, 0.0, 1.13), (-1.34, 0.39, 1.12), (-1.34, 0.78, 1.10),
    ]
    deck_faces = []
    for row in range(2):
        for col in range(4):
            a = row * 5 + col
            deck_faces.append((a, a + 1, a + 6, a + 5))
    mesh_panel("Rear deck shoulders", deck_vertices, deck_faces, PAINT, 0.035, 0.02)

    # Tapered roof crown; narrower at the rear with a shallow centre crown.
    roof_rows = [
        [(-0.96, -0.60, 1.54), (-0.96, -0.30, 1.565), (-0.96, 0.0, 1.575), (-0.96, 0.30, 1.565), (-0.96, 0.60, 1.54)],
        [(-0.48, -0.72, 1.625), (-0.48, -0.36, 1.65), (-0.48, 0.0, 1.66), (-0.48, 0.36, 1.65), (-0.48, 0.72, 1.625)],
        [(0.12, -0.72, 1.625), (0.12, -0.36, 1.65), (0.12, 0.0, 1.66), (0.12, 0.36, 1.65), (0.12, 0.72, 1.625)],
        [(0.45, -0.58, 1.55), (0.45, -0.29, 1.575), (0.45, 0.0, 1.585), (0.45, 0.29, 1.575), (0.45, 0.58, 1.55)],
    ]
    roof_vertices = [point for row in roof_rows for point in row]
    roof_faces = []
    for row in range(3):
        for col in range(4):
            a = row * 5 + col
            roof_faces.append((a, a + 1, a + 6, a + 5))
    mesh_panel("Floating sculpted roof", roof_vertices, roof_faces, PAINT, 0.045, 0.035)

    # Sloped beams and shaped side glazing define the cabin silhouette.
    for side in (-1, 1):
        y = side * 0.76
        beam("A pillar", (1.03, y, 1.05), (0.48, y * 0.91, 1.56), 0.055, PAINT)
        beam("B pillar", (-0.12, y, 1.02), (-0.12, y * 0.98, 1.56), 0.06, TRIM)
        beam("C pillar", (-1.18, y, 1.04), (-0.91, y * 0.91, 1.55), 0.075, PAINT)
        # Separate polygonal front/rear door glass with angled beltline and pillars.
        side_glass_y = side * 0.735
        mesh_panel("Front door glazing", [
            (0.40, side_glass_y, 1.535), (0.31, side_glass_y, 1.16),
            (-0.02, side_glass_y, 1.16), (-0.02, side_glass_y, 1.535),
        ], [(0, 1, 2, 3)], GLASS, 0.012, 0.008)
        mesh_panel("Rear door glazing", [
            (-0.10, side_glass_y, 1.535), (-0.10, side_glass_y, 1.16),
            (-0.88, side_glass_y, 1.16), (-0.88, side_glass_y, 1.535),
        ], [(0, 1, 2, 3)], GLASS, 0.012, 0.008)
        mesh_panel("Rear quarter glazing", [
            (-0.96, side_glass_y, 1.535), (-0.96, side_glass_y, 1.16),
            (-1.37, side * 0.70, 1.10), (-1.26, side * 0.70, 1.48),
        ], [(0, 1, 2, 3)], GLASS, 0.012, 0.008)

    # Broad swept windshield and rear hatch glass, each built as a true inclined plane.
    mesh_panel("Panoramic windshield", [
        (0.50, -0.66, 1.57), (0.50, 0.66, 1.57),
        (1.03, 0.70, 1.075), (1.03, -0.70, 1.075),
    ], [(0, 1, 2, 3)], GLASS, 0.018, 0.012)
    mesh_panel("Rear hatch glass", [
        (-1.30, -0.65, 1.49), (-1.30, 0.65, 1.49),
        (-1.72, 0.68, 1.08), (-1.72, -0.68, 1.08),
    ], [(0, 1, 2, 3)], GLASS, 0.018, 0.012)

    # Black wheel-arch lips visually separate tyres from the body shell.
    for x in (-WHEELBASE / 2, WHEELBASE / 2):
        for side in (-1, 1):
            bpy.ops.mesh.primitive_torus_add(
                major_segments=64, minor_segments=12, location=(x, side * 0.895, 0.50),
                major_radius=0.385, minor_radius=0.028, rotation=(math.pi / 2, 0, 0),
            )
            arch = bpy.context.object
            arch.name = "Satin wheel arch surround"
            finish(arch, TRIM)

    # Door shut-lines, handles and lower sill accents add production-car detail.
    for side in (-1, 1):
        for x0, x1, z0, z1 in ((0.43, -0.02, 1.105, 1.105), (-0.10, -0.91, 1.105, 1.105)):
            beam("Door beltline character crease",
                 (x0, side * 0.914, z0), (x1, side * 0.914, z1), 0.012, ACCENT)
        for x in (0.18, -0.54):
            cube("Flush door handle", (x, side * 0.925, 1.075), (0.19, 0.025, 0.035), ACCENT, 0.016)
        beam("Lower sculpted rocker trim",
             (0.95, side * 0.91, 0.49), (-1.50, side * 0.88, 0.49), 0.035, TRIM)
        # Thin window surrounds visually separate glass from the painted pillars.
        beam("Front window upper surround",
             (0.42, side * 0.748, 1.545), (-0.02, side * 0.748, 1.545), 0.012, TRIM)
        beam("Rear window upper surround",
             (-0.10, side * 0.748, 1.545), (-0.91, side * 0.748, 1.545), 0.012, TRIM)
        # Roof rails follow the roof taper rather than using floating rectangular bars.
        beam("Roof rail",
             (0.34, side * 0.59, 1.665), (-0.82, side * 0.59, 1.615), 0.018, ACCENT)

    # Front/rear fascias, light signatures and grille.
    cube("Front grille", (2.205, 0, 0.78), (0.035, 1.08, 0.27), TRIM, 0.07)
    cube("Front lower intake", (2.22, 0, 0.55), (0.04, 1.25, 0.12), TRIM, 0.04)
    for side in (-1, 1):
        cube("LED headlamp", (2.19, side * 0.64, 0.94), (0.045, 0.40, 0.10), ACCENT, 0.035)
        cube("Rear lamp", (-2.19, side * 0.66, 0.91), (0.04, 0.40, 0.13), ACCENT, 0.035)
        cube("Mirror housing", (0.82, side * 0.96, 1.18), (0.22, 0.18, 0.13), PAINT, 0.06)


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
        scene.render.filepath = str(Path(args.preview).resolve())
        scene.world.color = (0.025, 0.035, 0.05)
        preview_path = Path(args.preview).resolve()
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered vehicle preview: {preview_path}")



if __name__ == "__main__":
    main()
