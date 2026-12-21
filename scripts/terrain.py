"""Procedural lunar/crater terrain and boulder field generator with exact height queries
so spacecraft legs and props sit cleanly on the surface without clipping."""
from __future__ import annotations

import math
import random
from typing import Callable

import bpy
import bmesh
from mathutils import Vector


def _ensure_collection(name: str) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def _link(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def _make_regolith_material(name: str = "LunarRegolithMat") -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.08
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.65

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 1.6
    noise_micro.inputs["Detail"].default_value = 10.0
    noise_micro.inputs["Roughness"].default_value = 0.72

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.14, 0.145, 0.16, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.36, 0.35, 0.34, 1.0)

    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = 0.35
    bump1.inputs["Distance"].default_value = 0.12

    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = 0.18
    bump2.inputs["Distance"].default_value = 0.03

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18

    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])
    nt.links.new(noise_macro.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise_macro.outputs["Fac"], bump1.inputs["Height"])
    nt.links.new(noise_micro.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_crater_terrain(
    name: str = "LunarTerrain",
    size: float = 180.0,
    subdivisions: int = 160,
    seed: int = 1969,
    clear_center: tuple[float, float] = (0.0, 0.0),
    clear_radius: float = 9.5,
    extra_craters: list[tuple[float, float, float, float]] | None = None,
) -> tuple[bpy.types.Object, Callable[[float, float], float]]:
    """Generate a procedural cratered lunar terrain with a flat/clear landing zone.

    Returns (terrain_obj, height_fn(x, y) -> z).
    """
    rng = random.Random(seed)
    craters: list[tuple[float, float, float, float]] = list(extra_craters or [])

    # Generate multi-scale craters outside the landing clearing
    cx0, cy0 = clear_center
    for r_min, r_max, count, depth_mul in [
        (10.0, 22.0, 8, 0.18),
        (4.0, 10.0, 24, 0.21),
        (1.4, 4.0, 55, 0.23),
    ]:
        for _ in range(count):
            for _try in range(25):
                x = rng.uniform(-size * 0.45, size * 0.45)
                y = rng.uniform(-size * 0.45, size * 0.45)
                r = rng.uniform(r_min, r_max)
                dist_clear = math.hypot(x - cx0, y - cy0)
                if dist_clear > clear_radius + r * 1.15:
                    craters.append((x, y, r, r * depth_mul))
                    break

    def height_fn(x: float, y: float) -> float:
        # Broad gentle undulation
        z = (
            0.55 * math.sin(x * 0.045 + 0.6) * math.cos(y * 0.042 - 0.3)
            + 0.28 * math.sin((x + y) * 0.09)
            + 0.10 * math.cos(x * 0.23 - y * 0.19)
        )
        # Craters: smooth parabolic bowl + subtle raised ejecta rim
        for cx, cy, r, depth in craters:
            d = math.hypot(x - cx, y - cy)
            if d < r * 1.45:
                u = d / r
                if u < 1.0:
                    z -= depth * (1.0 - u * u) ** 1.35
                rim = math.exp(-((u - 1.04) / 0.18) ** 2)
                z += depth * 0.30 * rim

        # Smoothly flatten inside clear_center so lander pads sit flush at z ~= 0.0
        dc = math.hypot(x - cx0, y - cy0)
        if dc < clear_radius * 1.4:
            t = max(0.0, min(1.0, (dc - clear_radius * 0.65) / (clear_radius * 0.75)))
            smooth = t * t * (3.0 - 2.0 * t)
            z *= smooth
        return z

    # Build grid mesh via bmesh
    bm = bmesh.new()
    step = size / subdivisions
    half = size * 0.5
    grid = []
    for iy in range(subdivisions + 1):
        row = []
        y = -half + iy * step
        for ix in range(subdivisions + 1):
            x = -half + ix * step
            v = bm.verts.new((x, y, height_fn(x, y)))
            row.append(v)
        grid.append(row)

    for iy in range(subdivisions):
        for ix in range(subdivisions):
            bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))

    mesh = bpy.data.meshes.new(f"{name}Mesh")
    bm.to_mesh(mesh)
    bm.free()

    # Smooth shading
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(_make_regolith_material())
    col = _ensure_collection("Terrain")
    _link(obj, col)
    return obj, height_fn


def scatter_boulders(
    height_fn: Callable[[float, float], float],
    area_x: tuple[float, float] = (-45.0, 45.0),
    area_y: tuple[float, float] = (-45.0, 45.0),
    avoid_zones: list[tuple[float, float, float]] | None = None,
    cluster_center: tuple[float, float] | None = None,
    cluster_radius: float = 12.0,
    count: int = 75,
    scale_range: tuple[float, float] = (0.35, 2.2),
    seed: int = 77,
    name_prefix: str = "Boulder",
) -> list[bpy.types.Object]:
    """Scatter angular low-poly lunar boulders seated cleanly into height_fn(x, y)."""
    rng = random.Random(seed)
    col = _ensure_collection("Terrain")
    avoid = list(avoid_zones or [])

    mat = bpy.data.materials.new(f"{name_prefix}Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.24, 0.235, 0.23, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.88

    # Build 4 reusable angular rock meshes so memory stays tiny
    prototypes: list[bpy.types.Mesh] = []
    for k in range(4):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        prng = random.Random(seed * 31 + k)
        for v in bm.verts:
            n = Vector((
                prng.uniform(0.72, 1.25),
                prng.uniform(0.72, 1.25),
                prng.uniform(0.55, 1.05),
            ))
            v.co = Vector((v.co.x * n.x, v.co.y * n.y, v.co.z * n.z))
            # Flatten bottom slightly so rocks feel heavy and seated
            if v.co.z < -0.35:
                v.co.z = -0.35 + (v.co.z + 0.35) * 0.25
        m = bpy.data.meshes.new(f"{name_prefix}Proto{k}")
        bm.to_mesh(m)
        bm.free()
        m.materials.append(mat)
        prototypes.append(m)

    objs: list[bpy.types.Object] = []
    for i in range(count):
        placed = False
        for _ in range(30):
            if cluster_center is not None and i < int(count * 0.65):
                ang = rng.uniform(0.0, 2.0 * math.pi)
                rad = cluster_radius * math.sqrt(rng.random())
                x = cluster_center[0] + math.cos(ang) * rad
                y = cluster_center[1] + math.sin(ang) * rad
            else:
                x = rng.uniform(area_x[0], area_x[1])
                y = rng.uniform(area_y[0], area_y[1])
            if any(math.hypot(x - ax, y - ay) < ar for ax, ay, ar in avoid):
                continue
            placed = True
            break
        if not placed:
            continue

        s = rng.uniform(scale_range[0], scale_range[1])
        z = height_fn(x, y) + s * 0.16
        obj = bpy.data.objects.new(f"{name_prefix}_{i:03d}", prototypes[i % len(prototypes)])
        obj.location = (x, y, z)
        obj.rotation_euler = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.0, 6.28))
        obj.scale = (s * rng.uniform(0.8, 1.3), s * rng.uniform(0.8, 1.3), s * rng.uniform(0.55, 0.95))
        _link(obj, col)
        objs.append(obj)

    return objs
