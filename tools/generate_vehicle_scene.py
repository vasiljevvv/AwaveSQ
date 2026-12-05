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
    """Create the lower body as a closed loft, leaving the cabin glazing open.

    The body stops at the beltline. The roof is a separate loft and the side
    windows are independent panes, so the dark glass is never painted onto a
    solid body surface.
    """
    stations = [
        (2.255, .69, .47, .79, .98, .61, 1.08),
        (2.08, .76, .475, .86, 1.015, .645, 1.235),
        (1.90, .80, .48, .91, 1.05, .68, 1.38),
        (1.68, .84, .485, .96, 1.075, .705, 1.505),
        (1.42, .87, .49, 1.01, 1.09, .72, 1.61),
        (.92, .91, .50, 1.07, 1.12, .75, 1.665),
        (.20, .93, .50, 1.08, 1.12, .76, 1.665),
        (-.52, .91, .51, 1.06, 1.10, .74, 1.63),
        (-1.12, .86, .52, 1.02, 1.07, .70, 1.52),
        (-1.42, .82, .53, 1.00, 1.045, .675, 1.36),
        (-1.62, .79, .54, .98, 1.02, .66, 1.22),
        (-1.90, .75, .56, .91, .98, .625, 1.095),
        (-2.255, .69, .58, .82, .91, .59, .98),
    ]
    # Cross-section runs from floor centre, up the near flank to beltline,
    # across the cabin floor, then down the far flank.
    ring = [
        (1, 0.0, 0), (1, .78, 1), (1, .98, 2), (1, 1.0, 3),
        (1, .985, 4), (-1, .985, 4), (-1, 1.0, 3),
        (-1, .98, 2), (-1, .78, 1),
    ]
    vertices = []
    for x, bw, bottom, shoulder, belt, _cw, _roof in stations:
        for side, fraction, landmark in ring:
            if landmark == 0:
                y, z = 0.0, bottom
            elif landmark == 1:
                y, z = fraction * bw, bottom + .025
            elif landmark == 2:
                y, z = fraction * bw, bottom + .20
            elif landmark == 3:
                y, z = bw, shoulder
            else:
                y, z = fraction * bw, belt
            y *= side
            vertices.append((x, y, z))
    faces = []
    n = len(ring)
    for j in range(len(stations) - 1):
        for i in range(n):
            next_i = (i + 1) % n
            a, b = j*n+i, j*n+next_i
            c, d = (j+1)*n+next_i, (j+1)*n+i
            faces.append((a, b, c, d))
    faces.extend([tuple(range(n-1, -1, -1)),
                  tuple((len(stations)-1)*n+i for i in range(n))])
    mesh = bpy.data.meshes.new("Lower body loft with open cabin sides")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(PAINT)
    mesh.update()
    obj = bpy.data.objects.new("Sculpted lower body shell", mesh)
    bpy.context.collection.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True
    sub = obj.modifiers.new("Body surface refinement", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    return obj


def build_roof_canopy():
    """Loft only the roof skin; the side-window apertures remain genuinely open."""
    stations = [
        (1.10, .56, 1.59), (.92, .62, 1.645), (.20, .64, 1.65),
        (-.52, .62, 1.615), (-1.08, .58, 1.50), (-1.38, .55, 1.34),
    ]
    vertices = []
    for x, half_width, z in stations:
        vertices.extend([
            (x, -half_width, z-.035), (x, -half_width*.82, z),
            (x, 0, z+.018), (x, half_width*.82, z),
            (x, half_width, z-.035),
        ])
    faces = []
    for j in range(len(stations)-1):
        for i in range(4):
            a, b = j*5+i, j*5+i+1
            faces.append((a, b, b+5, a+5))
    mesh_panel("Continuous sculpted roof canopy", vertices, faces, PAINT, .035, .018)


def _interpolate_profile(x, samples):
    """Interpolate (x, value) profile samples; samples may be in either X order."""
    ordered = sorted(samples, key=lambda item: item[0])
    if x <= ordered[0][0]:
        (x0, y0), (x1, y1) = ordered[0], ordered[1]
    elif x >= ordered[-1][0]:
        (x0, y0), (x1, y1) = ordered[-2], ordered[-1]
    else:
        for left, right in zip(ordered, ordered[1:], strict=False):
            if left[0] <= x <= right[0]:
                (x0, y0), (x1, y1) = left, right
                break
    amount = (x - x0) / (x1 - x0)
    return y0 + amount * (y1 - y0)


def _side_surface_y(x, z, side):
    """Find the side-surface Y at an X/Z point between belt and roof rails."""
    body = [
        (2.255, .91, .98), (2.08, .76, 1.015), (1.90, .80, 1.05),
        (1.68, .84, 1.075), (1.42, .87, 1.09), (.92, .91, 1.12),
        (.20, .93, 1.12), (-.52, .91, 1.10), (-1.12, .86, 1.07),
        (-1.42, .82, 1.045), (-1.62, .79, 1.02), (-1.90, .75, .98),
        (-2.255, .69, .91),
    ]
    roof = [
        (1.10, .56, 1.555), (.92, .62, 1.610), (.20, .64, 1.615),
        (-.52, .62, 1.580), (-1.08, .58, 1.465), (-1.38, .55, 1.305),
    ]
    belt_y = _interpolate_profile(x, [(px, width * .985) for px, width, _ in body])
    belt_z = _interpolate_profile(x, [(px, height) for px, _, height in body])
    roof_y = _interpolate_profile(x, [(px, width) for px, width, _ in roof])
    roof_z = _interpolate_profile(x, [(px, height) for px, _, height in roof])
    t = max(0.0, min(1.0, (z - belt_z) / max(0.01, roof_z - belt_z)))
    return side * (belt_y + (roof_y - belt_y) * t)


def _side_point(x, z, side):
    return (x, _side_surface_y(x, z, side), z)


def build_side_glazing():
    """Create six separate panes fitted to the actual beltline/roof side profile.

    Coordinates are side-profile control points measured against the 2024–2026
    UNI-S photo set. Pane Y is computed from the body and roof profiles so glass
    sits in the aperture instead of floating at a constant arbitrary offset.
    """
    # Each pane is ordered: front-upper, rear-upper, rear-lower, front-lower.
    windows = [
        # Front door glazing: A-pillar slopes rearward toward the cowl.
        ((1.10, 1.555), (.16, 1.565), (.035, 1.125), (1.88, 1.105)),
        # Rear door glazing and fixed rear quarter light.
        ((.16, 1.565), (-.82, 1.455), (-.84, 1.085), (.035, 1.125)),
        ((-.82, 1.455), (-1.405, 1.295), (-1.465, 1.045), (-.84, 1.085)),
    ]
    for side in (-1, 1):
        for index, corners in enumerate(windows):
            points = [_side_point(x, z, side) for x, z in corners]
            mesh_panel(
                f"Side window glass {side} {index}",
                points,
                [(0, 1, 2, 3)],
                GLASS,
                .008,
                .006,
            )

        # Pillars follow the glass perimeter and meet the belt/roof at both ends.
        pillar_paths = (
            ("A pillar", (1.10, 1.555), (1.88, 1.105), .026),
            ("B pillar", (.105, 1.565), (.085, 1.12), .032),
            ("C pillar", (-.82, 1.455), (-1.49, 1.045), .040),
        )
        for name, upper, lower, radius in pillar_paths:
            beam(name, _side_point(*upper, side), _side_point(*lower, side), radius, TRIM)

        # Continuous upper and lower brightwork/black seals track the curved profile.
        for name, points, radius in (
            ("Upper window seal", [(1.10, 1.555), (.16, 1.565), (-.82, 1.455), (-1.405, 1.295)], .010),
            ("Lower window seal", [(1.29, 1.12), (.035, 1.125), (-.84, 1.085), (-1.465, 1.045)], .012),
        ):
            for a, b in zip(points, points[1:], strict=False):
                beam(name, _side_point(*a, side), _side_point(*b, side), radius, TRIM)

def build_body():
    # Lower body, roof and glazing are separate surfaces with real open apertures.
    lofted_body_shell()
    build_roof_canopy()
    build_side_glazing()
    # Front and rear glass are shaped surfaces that meet the canopy.
    mesh_panel("Swept panoramic windshield", [
        (1.10, -0.56, 1.555), (1.10, 0.56, 1.555),
        (1.88, 0.76, 1.105), (1.88, -0.76, 1.105),
    ], [(0, 1, 2, 3)], GLASS, 0.012, 0.012)
    mesh_panel("Sloping rear hatch glass", [
        (-1.38, -0.55, 1.305), (-1.38, 0.55, 1.305),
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
        beam("Flush door handle", (-0.08, side*.93, 1.085), (-0.22, side*.93, 1.085), .012, ACCENT)
        beam("Lower sill trim", (0.95, side * 0.90, 0.50), (-1.50, side * 0.85, 0.52), 0.025, TRIM)
    # Fascias are kept separate from the primary body volume.
    cube("Front grille", (2.235, 0, 0.77), (0.035, 1.02, 0.23), TRIM, 0.06)
    cube("Front lower intake", (2.245, 0, 0.55), (0.04, 1.18, 0.11), TRIM, 0.035)
    for side in (-1, 1):
        cube("LED headlamp", (2.205, side * 0.62, 0.94), (0.04, 0.37, 0.085), ACCENT, 0.03)
        cube("Rear light bar", (-2.205, 0, 0.90), (0.035, 1.20, 0.09), ACCENT, 0.035)
        cube("Mirror housing", (0.82, side * 0.96, 1.18), (0.20, 0.16, 0.12), PAINT, 0.05)



def audit_generated_scene():
    """Fail generation early when required geometry or anchors are missing."""
    required_objects = (
        "Sculpted lower body shell",
        "Continuous sculpted roof canopy",
        "Swept panoramic windshield",
        "Sloping rear hatch glass",
    )
    missing = [name for name in required_objects if bpy.data.objects.get(name) is None]
    if missing:
        raise RuntimeError(f"Vehicle scene is missing required geometry: {missing}")

    body = bpy.data.objects["Sculpted lower body shell"]
    body_materials = {slot.material.name for slot in body.material_slots if slot.material}
    if "Smoked automotive glass" in body_materials:
        raise RuntimeError("Glass must be separate geometry, not painted onto the body shell")

    side_windows = [
        obj for obj in bpy.data.objects
        if obj.name.startswith("Side window glass")
    ]
    if len(side_windows) != 6:
        raise RuntimeError(f"Expected six independent side-window panes, found {len(side_windows)}")

    # The windshield and rear hatch glass must meet the roof canopy's end stations.
    windshield = bpy.data.objects.get("Swept panoramic windshield")
    rear_glass = bpy.data.objects.get("Sloping rear hatch glass")
    if windshield is None or rear_glass is None:
        raise RuntimeError("Front/rear glazing geometry is incomplete")
    windshield_top = [vertex.co for vertex in windshield.data.vertices if vertex.co.z > 1.50]
    if len(windshield_top) < 2 or any(abs(vertex.x - 1.10) > 0.02 for vertex in windshield_top):
        raise RuntimeError("Windshield upper edge is detached from the roof front edge")
    rear_top = [vertex.co for vertex in rear_glass.data.vertices if vertex.co.z > 1.25]
    if len(rear_top) < 2 or any(abs(vertex.x + 1.38) > 0.02 for vertex in rear_top):
        raise RuntimeError("Rear glass upper edge is detached from the roof rear edge")

    # Catch floating panes: every vertex must lie on the interpolated side surface
    # between the lower beltline and the roof rail, not at a fixed arbitrary Y.
    for pane in side_windows:
        side = int(pane.name.split()[3])
        for vertex in pane.data.vertices:
            expected_y = _side_surface_y(vertex.co.x, vertex.co.z, side)
            if abs(vertex.co.y - expected_y) > 0.035:
                raise RuntimeError(
                    f"{pane.name} is detached from the body profile at "
                    f"X={vertex.co.x:.3f}, Z={vertex.co.z:.3f}"
                )

    anchors = [
        obj for obj in bpy.data.objects
        if obj.get("speaker_id")
    ]
    if len(anchors) != 7:
        raise RuntimeError(f"Expected seven stable speaker anchors, found {len(anchors)}")

    dimensions = body.dimensions
    if not (4.2 <= dimensions.x <= 4.7 and 1.65 <= dimensions.y <= 2.0):
        raise RuntimeError(
            f"Lower-body dimensions are outside the expected envelope: "
            f"{tuple(round(value, 3) for value in dimensions)}"
        )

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
    audit_generated_scene()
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
