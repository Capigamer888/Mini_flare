"""Generador Blender 4.x de cúmulos esculpidos de garras, cristales o rocas fracturadas (.glb).

Combina primitivas deformadas + `REMESH` (Voxel) + modificadores `DISPLACE` (Voronoi y Clouds)
y optimización final con `roblox_optimizer.py`.

Parámetros soportados en `params`:
- `count` (int, defecto 9): número de picos/garras en el cúmulo.
- `radius` (float, defecto 2.5): radio base de distribución del cúmulo.
- `height` (float, defecto 4.0): altura máxima de los cristales/garras.
- `roughness` (float, defecto 0.35): intensidad de fractura y rugosidad procedural.
- `seed` (int, defecto 42): semilla determinista.
- `max_triangles` (int, defecto 8000): presupuesto máximo de triángulos para Roblox.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import roblox_optimizer  # noqa: E402


def _build_curved_spike_bmesh(
    bm: bmesh.types.BMesh,
    *,
    origin: Vector,
    azimuth: float,
    tilt: float,
    spike_height: float,
    base_radius: float,
    bend: float,
    rng: random.Random,
) -> None:
    """Añade una garra/cristal orgánico facetado directamente al `BMesh` compartido."""
    sides = rng.randint(5, 7)
    rings = 5
    spin = rng.uniform(0.0, 2.0 * math.pi)
    side_scales = [rng.uniform(0.75, 1.25) for _ in range(sides)]

    dir_xy = Vector((math.cos(azimuth), math.sin(azimuth), 0.0))
    perp_xy = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
    up_axis = (dir_xy * math.sin(tilt) + Vector((0.0, 0.0, math.cos(tilt)))).normalized()
    side_axis = perp_xy.normalized()
    fwd_axis = side_axis.cross(up_axis).normalized()

    ring_verts: list[list[bmesh.types.BMVert]] = []
    for r_idx in range(rings):
        frac = r_idx / float(rings)
        ring_r = base_radius * math.pow(1.0 - frac, 0.72) * (1.0 + 0.12 * math.sin(frac * math.pi))
        # Curvatura progresiva tipo garra hacia afuera o adentro.
        curve_offset = fwd_axis * (bend * spike_height * (frac * frac))
        center = origin + up_axis * (frac * spike_height) + curve_offset

        verts: list[bmesh.types.BMVert] = []
        for s_idx in range(sides):
            ang = spin + (2.0 * math.pi * s_idx / sides)
            local_r = ring_r * side_scales[s_idx]
            pos = center + side_axis * (local_r * math.cos(ang)) + fwd_axis * (local_r * math.sin(ang))
            verts.append(bm.verts.new(pos))
        ring_verts.append(verts)

    tip_pos = origin + up_axis * spike_height + fwd_axis * (bend * spike_height)
    tip_vert = bm.verts.new(tip_pos)

    # Cierra base inferior para volumen sólido apto para Voxel Remesh.
    try:
        bm.faces.new(list(reversed(ring_verts[0])))
    except ValueError:
        pass

    for r_idx in range(rings - 1):
        curr_ring = ring_verts[r_idx]
        next_ring = ring_verts[r_idx + 1]
        for s_idx in range(sides):
            s_next = (s_idx + 1) % sides
            try:
                bm.faces.new([curr_ring[s_idx], curr_ring[s_next], next_ring[s_next], next_ring[s_idx]])
            except ValueError:
                pass

    top_ring = ring_verts[-1]
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        try:
            bm.faces.new([top_ring[s_idx], top_ring[s_next], tip_vert])
        except ValueError:
            pass


def _create_cluster_base(
    *,
    count: int,
    radius: float,
    height: float,
    rng: random.Random,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("SpikeClusterBase")
    bm = bmesh.new()

    # Núcleo rocoso base que une la raíz de los picos al remeshear.
    bmesh.ops.create_icosphere(
        bm,
        subdivisions=2,
        radius=radius * 0.48,
        matrix=Matrix.Scale(0.45, 4, (0.0, 0.0, 1.0)),
    )

    for idx in range(count):
        is_hero = idx == 0
        azimuth = (2.0 * math.pi * idx / max(1, count)) + rng.uniform(-0.3, 0.3)
        dist = 0.0 if is_hero else radius * rng.uniform(0.22, 0.85)
        tilt = rng.uniform(0.05, 0.18) if is_hero else rng.uniform(0.24, 0.72)
        spike_h = height * (rng.uniform(0.92, 1.05) if is_hero else rng.uniform(0.45, 0.88))
        base_r = max(0.18, radius * (0.34 if is_hero else rng.uniform(0.16, 0.28)))
        bend = rng.uniform(-0.18, 0.24)

        origin = Vector((dist * math.cos(azimuth), dist * math.sin(azimuth), -0.08 * height))
        _build_curved_spike_bmesh(
            bm,
            origin=origin,
            azimuth=azimuth,
            tilt=tilt,
            spike_height=spike_h,
            base_radius=base_r,
            bend=bend,
            rng=rng,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("SculptedCluster", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _apply_sculpt_modifiers(
    obj: bpy.types.Object,
    *,
    radius: float,
    height: float,
    roughness: float,
    seed: int,
) -> None:
    """Fusiona el cúmulo con Voxel Remesh y aplica desplazamiento procedural Voronoi + Clouds."""
    scale_ref = max(radius, height, 0.5)
    voxel_size = max(0.03, scale_ref / 30.0)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # 1) Remesh Voxel para unir intersecciones en una silueta orgánica continua.
    remesh = obj.modifiers.new(name="ClusterRemesh", type="REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = voxel_size
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)

    if roughness <= 0.0:
        return

    # Empty desplazado por `seed` para ruido determinista reproducible.
    offset_empty = bpy.data.objects.new("NoiseSeedOffset", None)
    offset_empty.location = Vector((seed * 1.37, seed * 2.19, seed * 0.73))
    bpy.context.collection.objects.link(offset_empty)

    # 2) Fracturas facetadas tipo Voronoi.
    voronoi_tex = bpy.data.textures.new(name="SpikeVoronoi", type="VORONOI")
    voronoi_tex.noise_scale = max(0.15, scale_ref * 0.28)
    voronoi_tex.distance_metric = "DISTANCE"

    disp_voronoi = obj.modifiers.new(name="DisplaceVoronoi", type="DISPLACE")
    disp_voronoi.texture = voronoi_tex
    disp_voronoi.texture_coords = "OBJECT"
    disp_voronoi.texture_coords_object = offset_empty
    disp_voronoi.strength = roughness * scale_ref * 0.14
    disp_voronoi.mid_level = 0.5

    # 3) Rugosidad secundaria orgánica tipo Clouds.
    clouds_tex = bpy.data.textures.new(name="SpikeClouds", type="CLOUDS")
    clouds_tex.noise_scale = max(0.10, scale_ref * 0.16)
    clouds_tex.noise_depth = 3

    disp_clouds = obj.modifiers.new(name="DisplaceClouds", type="DISPLACE")
    disp_clouds.texture = clouds_tex
    disp_clouds.texture_coords = "OBJECT"
    disp_clouds.texture_coords_object = offset_empty
    disp_clouds.strength = roughness * scale_ref * 0.06
    disp_clouds.mid_level = 0.5

    bpy.ops.object.modifier_apply(modifier=disp_voronoi.name)
    bpy.ops.object.modifier_apply(modifier=disp_clouds.name)

    bpy.data.objects.remove(offset_empty, do_unlink=True)


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = config["output_path"]
    params = config.get("params", {})

    count = max(1, int(params.get("count", 9)))
    radius = max(0.2, float(params.get("radius", 2.5)))
    height = max(0.3, float(params.get("height", 4.0)))
    roughness = max(0.0, float(params.get("roughness", 0.35)))
    seed = int(params.get("seed", 42))
    max_triangles = int(params.get("max_triangles", roblox_optimizer.DEFAULT_MAX_TRIANGLES))
    pivot = str(params.get("pivot", "bottom"))
    raw_target_size = params.get("target_size_studs")
    target_size_studs = float(raw_target_size) if raw_target_size is not None else None
    material_preset = str(params.get("material_preset", "none"))
    primary_color = params.get("primary_color")
    accent_color = params.get("accent_color")
    texture_size = int(params.get("texture_size", 1024))

    roblox_optimizer.clear_scene()
    rng = random.Random(seed)

    cluster = _create_cluster_base(count=count, radius=radius, height=height, rng=rng)
    _apply_sculpt_modifiers(cluster, radius=radius, height=height, roughness=roughness, seed=seed)

    roblox_optimizer.optimize_and_export(
        cluster,
        output_path,
        max_triangles=max_triangles,
        pivot=pivot,
        name="SculptedSpikeCluster",
        target_size_studs=target_size_studs,
        material_preset=material_preset,
        primary_color=primary_color,
        accent_color=accent_color,
        texture_size=texture_size,
        seed=seed,
    )


if __name__ == "__main__":
    main()
