"""Warm cinematic documentary lighting, world, starfield, and Eevee Next compositor bloom
for Blender 4.2-4.5 LTS."""
from __future__ import annotations

import math
import random
import bpy
from mathutils import Euler, Vector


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


def configure_eevee(
    scene: bpy.types.Scene,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    samples: int = 32,
    exposure: float = 0.25,
    bloom_threshold: float = 1.15,
    bloom_mix: float = -0.65,
) -> None:
    """Configure Blender 4.5 Eevee Next with AgX color management and compositor Fog Glow bloom."""
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15

    # Eevee Next quality settings (safe attribute guards for 4.2-4.5)
    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = samples
    if hasattr(eevee, "taa_samples"):
        eevee.taa_samples = min(16, samples)
    if hasattr(eevee, "use_shadows"):
        eevee.use_shadows = True
    if hasattr(eevee, "use_raytracing"):
        eevee.use_raytracing = True
    if hasattr(eevee, "volumetric_tile_size"):
        eevee.volumetric_tile_size = "4"
    if hasattr(eevee, "volumetric_samples"):
        eevee.volumetric_samples = 48

    # AgX color management for warm cinematic highlights without clipping
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        try:
            scene.view_settings.look = "Medium High Contrast"
        except Exception:
            pass
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0

    # Compositor: subtle FOG_GLOW bloom + gentle warm highlight polish
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)

    glare = tree.nodes.new("CompositorNodeGlare")
    glare.location = (0, 0)
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = bloom_threshold
    glare.mix = bloom_mix
    glare.size = 7

    comp = tree.nodes.new("CompositorNodeComposite")
    comp.location = (300, 0)

    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], comp.inputs["Image"])


def setup_documentary_rig(
    scene: bpy.types.Scene,
    key_color: tuple[float, float, float] = (1.0, 0.56, 0.36),
    key_energy: float = 6.0,
    key_elevation_deg: float = 17.0,
    key_azimuth_deg: float = 38.0,
    rim_color: tuple[float, float, float] = (1.0, 0.93, 0.82),
    rim_energy: float = 1.4,
    fill_color: tuple[float, float, float] = (0.35, 0.50, 0.78),
    fill_energy: float = 0.55,
    world_color: tuple[float, float, float] = (0.006, 0.010, 0.024),
    add_fog: bool = True,
    fog_density: float = 0.0018,
    fog_radius: float = 95.0,
) -> dict[str, bpy.types.Object]:
    """Build the warm coral/amber key + cream rim + deep blue-black shadow documentary rig."""
    col = _ensure_collection("Lighting")

    # World: deep blue-black space with subtle cool ambient so dark terrain stays readable
    world = bpy.data.worlds.get("DocWorld") or bpy.data.worlds.new("DocWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()
    bg = wnodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*world_color, 1.0)
    bg.inputs["Strength"].default_value = 0.45
    out = wnodes.new("ShaderNodeOutputWorld")
    wlinks.new(bg.outputs["Background"], out.inputs["Surface"])

    lights: dict[str, bpy.types.Object] = {}

    # 1. Low coral/amber Sun Key Light (#D97757-inspired warm sun raking across craters)
    key_data = bpy.data.lights.new("DocKeySun", type="SUN")
    key_data.color = key_color
    key_data.energy = key_energy
    key_data.angle = math.radians(1.6)
    key_obj = bpy.data.objects.new("DocKeySun", key_data)
    key_obj.rotation_euler = Euler(
        (math.radians(90.0 - key_elevation_deg), 0.0, math.radians(key_azimuth_deg)),
        "XYZ",
    )
    _link(key_obj, col)
    lights["key"] = key_obj

    # 2. Cream Rim Sun (separates spacecraft & crater rims cleanly from black sky)
    rim_data = bpy.data.lights.new("DocRimSun", type="SUN")
    rim_data.color = rim_color
    rim_data.energy = rim_energy
    rim_data.angle = math.radians(4.0)
    rim_obj = bpy.data.objects.new("DocRimSun", rim_data)
    rim_obj.rotation_euler = Euler(
        (math.radians(68.0), 0.0, math.radians(key_azimuth_deg + 155.0)),
        "XYZ",
    )
    _link(rim_obj, col)
    lights["rim"] = rim_obj

    # 3. Subtle cool blue earthshine fill (keeps deep shadows blue-black, never muddy)
    fill_data = bpy.data.lights.new("DocEarthFill", type="SUN")
    fill_data.color = fill_color
    fill_data.energy = fill_energy
    fill_data.angle = math.radians(28.0)
    fill_obj = bpy.data.objects.new("DocEarthFill", fill_data)
    fill_obj.rotation_euler = Euler(
        (math.radians(32.0), 0.0, math.radians(key_azimuth_deg - 110.0)),
        "XYZ",
    )
    _link(fill_obj, col)
    lights["fill"] = fill_obj

    # 4. Localized low atmospheric haze box (kept thin so distant Earth & lander stay crisp)
    if add_fog and fog_density > 0:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 6.0))
        fog_obj = bpy.context.active_object
        fog_obj.name = "DocHazeVolume"
        fog_obj.scale = (fog_radius * 2.0, fog_radius * 2.0, 18.0)
        mat = bpy.data.materials.new("DocHazeMat")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (0.95, 0.72, 0.56, 1.0)
        vol.inputs["Density"].default_value = fog_density
        vol.inputs["Anisotropy"].default_value = 0.55
        mout = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(vol.outputs["Volume"], mout.inputs["Volume"])
        fog_obj.data.materials.append(mat)
        _link(fog_obj, col)
        lights["fog"] = fog_obj

    return lights


def add_starfield(
    count: int = 450,
    radius: float = 320.0,
    min_z_ratio: float = 0.03,
    seed: int = 1969,
) -> bpy.types.Object:
    """Create a clean baked star dome mesh with emissive stars (bright and flicker-free)."""
    rng = random.Random(seed)
    col = _ensure_collection("Lighting")

    mesh = bpy.data.meshes.new("StarfieldMesh")
    verts = []
    faces = []
    v_idx = 0

    for _ in range(count):
        u = rng.random()
        v = rng.uniform(min_z_ratio, 1.0)
        theta = 2.0 * math.pi * u
        phi = math.acos(v)
        cx = radius * math.sin(phi) * math.cos(theta)
        cy = radius * math.sin(phi) * math.sin(theta)
        cz = radius * math.cos(phi)
        center = Vector((cx, cy, cz))
        normal = -center.normalized()
        up = Vector((0.0, 0.0, 1.0))
        if abs(normal.dot(up)) > 0.95:
            up = Vector((1.0, 0.0, 0.0))
        right = normal.cross(up).normalized()
        ortho_up = right.cross(normal).normalized()
        size = rng.uniform(0.22, 0.62)
        p0 = center - right * size - ortho_up * size
        p1 = center + right * size - ortho_up * size
        p2 = center + right * size + ortho_up * size
        p3 = center - right * size + ortho_up * size
        verts.extend([p0, p1, p2, p3])
        faces.append((v_idx, v_idx + 1, v_idx + 2, v_idx + 3))
        v_idx += 4

    mesh.from_pydata(verts, [], faces)
    mesh.update()

    obj = bpy.data.objects.new("Starfield", mesh)
    mat = bpy.data.materials.new("StarMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.98, 0.96, 0.92, 1.0)
    em.inputs["Strength"].default_value = 3.2
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    _link(obj, col)
    return obj
