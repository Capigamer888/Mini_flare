"""Generador Blender 4.x de zarcillos, tentáculos, raíces o cuerpos serpentinos orgánicos (.glb).

Parámetros soportados en `params`:
- `count` (int, defecto 5): número de zarcillos.
- `length` (float, defecto 6.0): longitud aproximada de cada zarcillo.
- `thickness` (float, defecto 0.26): radio base del bevel en la raíz.
- `twist` (float, defecto 2.0): número de vueltas de torsión (tilt) a lo largo del zarcillo.
- `curl` (float, defecto 0.85): intensidad de curvatura y desplazamiento serpenteante.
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
from mathutils import Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import roblox_optimizer  # noqa: E402


def _ensure_tubular_uvs(obj: bpy.types.Object, length: float) -> None:
    """Garantiza UVs continuos a lo largo de la longitud (V) y circunferencia (U) para scroll en Roblox."""
    mesh = obj.data
    if len(mesh.uv_layers) > 0:
        # Normaliza los UVs generados por la curva para que V/U queden limpios y continuos.
        return

    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    inv_len = 1.0 / max(length, 1e-4)

    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            u = (math.atan2(co.y, co.x) + math.pi) / (2.0 * math.pi)
            v = max(0.0, min(1.0, co.z * inv_len))
            loop[uv_layer].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _create_single_tendril(
    index: int,
    *,
    count: int,
    length: float,
    thickness: float,
    twist: float,
    curl: float,
    rng: random.Random,
) -> bpy.types.Object:
    curve_data = bpy.data.curves.new(name=f"TendrilCurve_{index}", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 8
    curve_data.bevel_depth = thickness * rng.uniform(0.82, 1.18)
    curve_data.bevel_resolution = 4
    curve_data.use_fill_caps = False
    if hasattr(curve_data, "use_uv_as_generated"):
        curve_data.use_uv_as_generated = False

    spline = curve_data.splines.new(type="BEZIER")
    num_points = 7
    spline.bezier_points.add(num_points - 1)

    base_angle = (2.0 * math.pi * index / max(1, count)) + rng.uniform(-0.25, 0.25)
    root_radius = 0.0 if count == 1 else thickness * rng.uniform(0.8, 1.8)
    spiral_dir = 1.0 if rng.random() >= 0.5 else -1.0
    phase_x = rng.uniform(0.0, 2.0 * math.pi)
    phase_y = rng.uniform(0.0, 2.0 * math.pi)
    tendril_len = length * rng.uniform(0.85, 1.15)
    flare_out = curl * rng.uniform(0.55, 1.25)

    for p_idx, pt in enumerate(spline.bezier_points):
        frac = p_idx / float(num_points - 1)
        swirl = base_angle + spiral_dir * frac * (0.8 + curl * 1.4)
        radial_spread = root_radius + (frac ** 1.15) * flare_out * (0.35 * tendril_len)

        wiggle_amp = curl * 0.22 * tendril_len * math.sin(frac * math.pi)
        wx = wiggle_amp * math.sin(frac * math.pi * 2.4 + phase_x)
        wy = wiggle_amp * math.cos(frac * math.pi * 2.1 + phase_y)

        # Crece en +Z (Blender Z-up -> Roblox +Y tras export_yup=True).
        x = radial_spread * math.cos(swirl) + wx
        y = radial_spread * math.sin(swirl) + wy
        z = frac * tendril_len * (1.0 - 0.12 * curl * (frac ** 2))

        pt.co = Vector((x, y, z))
        pt.handle_left_type = "AUTO"
        pt.handle_right_type = "AUTO"
        # Grosor variable de raíz (1.0) a punta afilada (0.05).
        pt.radius = max(0.05, math.pow(1.0 - frac, 0.75))
        # Torsión continua a lo largo del zarcillo.
        pt.tilt = frac * twist * 2.0 * math.pi * spiral_dir

    curve_obj = bpy.data.objects.new(f"Tendril_{index}", curve_data)
    bpy.context.collection.objects.link(curve_obj)

    mesh_obj = roblox_optimizer.convert_to_mesh(curve_obj)
    _ensure_tubular_uvs(mesh_obj, tendril_len)
    return mesh_obj


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = config["output_path"]
    params = config.get("params", {})

    count = max(1, int(params.get("count", 5)))
    length = max(0.2, float(params.get("length", 6.0)))
    thickness = max(0.02, float(params.get("thickness", 0.26)))
    twist = float(params.get("twist", 2.0))
    curl = max(0.0, float(params.get("curl", 0.85)))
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

    tendrils = [
        _create_single_tendril(
            idx,
            count=count,
            length=length,
            thickness=thickness,
            twist=twist,
            curl=curl,
            rng=rng,
        )
        for idx in range(count)
    ]

    roblox_optimizer.optimize_and_export(
        tendrils,
        output_path,
        max_triangles=max_triangles,
        pivot=pivot,
        name="OrganicTendrils",
        target_size_studs=target_size_studs,
        material_preset=material_preset,
        primary_color=primary_color,
        accent_color=accent_color,
        texture_size=texture_size,
        seed=seed,
    )


if __name__ == "__main__":
    main()
