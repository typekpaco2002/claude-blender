"""Smooth documentary camera rigs (push-in, orbit, crane, multi-shot marker switcher)
and 9:16 vertical camera pass helper for Blender 4.2-4.5 LTS."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import bpy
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


def create_camera(
    name: str,
    lens: float = 38.0,
    clip_start: float = 0.1,
    clip_end: float = 1000.0,
    dof_target: bpy.types.Object | None = None,
    fstop: float = 4.0,
) -> bpy.types.Object:
    col = _ensure_collection("Cameras")
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.clip_start = clip_start
    cdata.clip_end = clip_end
    if dof_target is not None:
        cdata.dof.use_dof = True
        cdata.dof.focus_object = dof_target
        cdata.dof.aperture_fstop = fstop
    cobj = bpy.data.objects.new(name, cdata)
    _link(cobj, col)
    return cobj


def _aim_at(cam: bpy.types.Object, target: bpy.types.Object | tuple[float, float, float]) -> bpy.types.Object:
    """Attach a TRACK_TO constraint so the camera stays rock-steady on target."""
    if isinstance(target, bpy.types.Object):
        t_obj = target
    else:
        col = _ensure_collection("Cameras")
        t_obj = bpy.data.objects.new(f"{cam.name}_Target", None)
        t_obj.location = Vector(target)
        _link(t_obj, col)
    con = cam.constraints.new(type="TRACK_TO")
    con.target = t_obj
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    return t_obj


def _set_interp(obj: bpy.types.Object, interp: str = "BEZIER") -> None:
    if not obj.animation_data or not obj.animation_data.action:
        return
    for fc in obj.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = interp


def animate_push_in(
    cam: bpy.types.Object,
    target: bpy.types.Object | tuple[float, float, float],
    start_pos: tuple[float, float, float],
    end_pos: tuple[float, float, float],
    f_start: int,
    f_end: int,
    interp: str = "BEZIER",
) -> bpy.types.Object:
    """Smooth linear/eased documentary push-in toward target."""
    t_obj = _aim_at(cam, target)
    cam.location = Vector(start_pos)
    cam.keyframe_insert("location", frame=f_start)
    cam.location = Vector(end_pos)
    cam.keyframe_insert("location", frame=f_end)
    _set_interp(cam, interp)
    return t_obj


def animate_orbit(
    cam: bpy.types.Object,
    target: bpy.types.Object | tuple[float, float, float],
    center: tuple[float, float, float],
    radius_start: float,
    radius_end: float,
    z_start: float,
    z_end: float,
    angle_start_deg: float,
    angle_end_deg: float,
    f_start: int,
    f_end: int,
    steps: int = 16,
) -> bpy.types.Object:
    """Smooth orbital sweep around a center point."""
    t_obj = _aim_at(cam, target)
    cx, cy, _ = center
    for i in range(steps + 1):
        u = i / steps
        # Smoothstep ease
        s = u * u * (3.0 - 2.0 * u)
        fr = int(round(f_start + (f_end - f_start) * u))
        ang = math.radians(angle_start_deg + (angle_end_deg - angle_start_deg) * s)
        rad = radius_start + (radius_end - radius_start) * s
        z = z_start + (z_end - z_start) * s
        cam.location = (cx + math.cos(ang) * rad, cy + math.sin(ang) * rad, z)
        cam.keyframe_insert("location", frame=fr)
    _set_interp(cam, "BEZIER")
    return t_obj


def animate_crane(
    cam: bpy.types.Object,
    target_start: tuple[float, float, float],
    target_end: tuple[float, float, float],
    cam_start: tuple[float, float, float],
    cam_end: tuple[float, float, float],
    f_start: int,
    f_end: int,
) -> bpy.types.Object:
    """Documentary crane move with animated aim target."""
    t_obj = _aim_at(cam, target_start)
    t_obj.location = Vector(target_start)
    t_obj.keyframe_insert("location", frame=f_start)
    t_obj.location = Vector(target_end)
    t_obj.keyframe_insert("location", frame=f_end)
    _set_interp(t_obj, "BEZIER")

    cam.location = Vector(cam_start)
    cam.keyframe_insert("location", frame=f_start)
    cam.location = Vector(cam_end)
    cam.keyframe_insert("location", frame=f_end)
    _set_interp(cam, "BEZIER")
    return t_obj


def bind_camera_shots(
    scene: bpy.types.Scene,
    shots: Iterable[tuple[int, bpy.types.Object]],
) -> None:
    """Bind cameras to frame cuts via Blender timeline markers."""
    scene.timeline_markers.clear()
    shot_list = list(shots)
    for idx, (frame, cam) in enumerate(shot_list):
        m = scene.timeline_markers.new(f"S{idx + 1:02d}_{cam.name}", frame=frame)
        m.camera = cam
    if shot_list:
        scene.camera = shot_list[0][1]


def save_vertical_pass(
    scene: bpy.types.Scene,
    out_blend: str | Path,
    width: int = 1080,
    height: int = 1920,
    lens_scale: float = 0.72,
    sensor_fit: str = "VERTICAL",
) -> Path:
    """Save a 9:16 vertical camera pass .blend of the current scene, then restore 16:9 settings."""
    out_path = Path(out_blend).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    orig_x, orig_y = scene.render.resolution_x, scene.render.resolution_y
    orig_cams = []
    for obj in bpy.data.objects:
        if obj.type == "CAMERA":
            orig_cams.append((obj.data, obj.data.lens, obj.data.sensor_fit))
            obj.data.sensor_fit = sensor_fit
            obj.data.lens = max(18.0, obj.data.lens * lens_scale)

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))

    # Restore original 16:9 settings
    scene.render.resolution_x = orig_x
    scene.render.resolution_y = orig_y
    for cdata, lens, sfit in orig_cams:
        cdata.lens = lens
        cdata.sensor_fit = sfit

    return out_path
