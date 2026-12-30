"""Generador Blender 4.x de telas, capas o cintas orgánicas onduladas/rasgadas (.glb).

Combina malla subdividida con UVs continuos, bordes rasgados (`tear_amount`), simulación
breve `CLOTH` congelada en `frame` y grosor sutil (`SOLIDIFY`), optimizada con `roblox_optimizer.py`.

Parámetros soportados en `params`:
- `length` (float, defecto 8.0): longitud de la cinta/tela.
- `width` (float, defecto 2.2): ancho de la cinta/tela.
- `waves` (int, defecto 3): cantidad de ondas/pliegues a lo largo de la cinta.
- `frame` (int, defecto 15): cuadro donde se congela la simulación `CLOTH`.
- `tear_amount` (float, defecto 0.25): intensidad de bordes rasgados en `[0.0, 1.0]`.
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


def _create_ribbon_mesh(
    *,
    length: float,
    width: float,
    waves: int,
    tear_amount: float,
    rng: random.Random,
) -> tuple[bpy.types.Object, list[int]]:
    """Construye la malla subdividida con UVs `[0, 1]`, pliegues iniciales y rasgaduras."""
    seg_u = max(16, min(64, waves * 12))
    seg_v = 12
    phase_a = rng.uniform(0.0, 2.0 * math.pi)
    phase_b = rng.uniform(0.0, 2.0 * math.pi)

    mesh = bpy.data.meshes.new("ClothRibbonBase")
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    grid_verts: list[list[bmesh.types.BMVert]] = []
    for i in range(seg_u + 1):
        u = i / float(seg_u)
        row: list[bmesh.types.BMVert] = []
        # Perfil de bordes irregulares en la mitad final cuando tear_amount > 0.
        edge_jitter = (
            tear_amount * width * 0.24 * (u ** 1.3) * math.sin(u * math.pi * (waves * 2.5) + phase_b)
        )
        for j in range(seg_v + 1):
            v = j / float(seg_v)
            s = (v - 0.5) * 2.0  # [-1, 1]

            # Recoge ligeramente la cola de la cinta y añade irregularidad orgánica en los bordes.
            taper = 1.0 - 0.22 * (u ** 1.4)
            border_noise = 0.0
            if tear_amount > 0.0 and (j == 0 or j == seg_v):
                border_noise = rng.uniform(-0.35, 0.15) * tear_amount * width * (u ** 0.9)

            x = u * length
            y = s * (width * 0.5 * taper) + edge_jitter + border_noise
            # Pliegues iniciales suaves para romper simetría antes de la simulación de tela.
            wave_z = (
                0.28 * width * u * math.sin(u * waves * 2.0 * math.pi + phase_a)
                + 0.10 * width * math.cos(v * math.pi * 2.0 + u * waves * math.pi + phase_b)
            )
            row.append(bm.verts.new(Vector((x, y, wave_z))))
        grid_verts.append(row)

    # Crea caras con UVs limpios y recorta jirones rasgados en el extremo final según `tear_amount`.
    for i in range(seg_u):
        u0 = i / float(seg_u)
        u1 = (i + 1) / float(seg_u)
        for j in range(seg_v):
            v0 = j / float(seg_v)
            v1 = (j + 1) / float(seg_v)

            if tear_amount > 0.0 and u0 > 0.58:
                dist_from_edge = min(v0, 1.0 - v1)
                tail_factor = (u0 - 0.58) / 0.42
                tear_prob = tear_amount * tail_factor * (0.85 if dist_from_edge < 0.20 else 0.40)
                if rng.random() < tear_prob:
                    continue

            v00 = grid_verts[i][j]
            v10 = grid_verts[i + 1][j]
            v11 = grid_verts[i + 1][j + 1]
            v01 = grid_verts[i][j + 1]
            face = bm.faces.new([v00, v10, v11, v01])
            face_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for loop, uv in zip(face.loops, face_uvs):
                loop[uv_layer].uv = uv

    # Elimina vértices sueltos que hayan quedado desconectados tras los recortes rasgados.
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    bm.verts.index_update()
    pin_indices = [v.index for v in bm.verts if v.co.x <= (length / float(seg_u)) * 0.5]

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("ClothRibbon", mesh)
    bpy.context.collection.objects.link(obj)
    return obj, pin_indices


def _simulate_and_bake_cloth(
    obj: bpy.types.Object,
    pin_indices: list[int],
    *,
    waves: int,
    frame: int,
    width: float,
    rng: random.Random,
) -> bpy.types.Object:
    """Ejecuta simulación `CLOTH` breve con viento direccional, congela en `frame` y aplica `SOLIDIFY`."""
    pin_group = obj.vertex_groups.new(name="Pin")
    if pin_indices:
        pin_group.add(pin_indices, 1.0, "REPLACE")

    cloth_mod = obj.modifiers.new(name="RibbonCloth", type="CLOTH")
    cloth_mod.settings.quality = 5
    cloth_mod.settings.mass = 0.25
    cloth_mod.settings.air_damping = 1.2
    cloth_mod.settings.tension_stiffness = 12.0
    cloth_mod.settings.bending_stiffness = 0.6
    cloth_mod.settings.vertex_group_mass = pin_group.name

    # Campo de viento suave con ruido para crear pliegues orgánicos en pocos frames.
    bpy.ops.object.effector_add(type="WIND", location=(-1.5, 0.0, 0.2))
    wind_obj = bpy.context.view_layer.objects.active
    assert wind_obj is not None
    wind_obj.rotation_euler = (0.0, math.radians(82.0), rng.uniform(-0.25, 0.25))
    wind_obj.field.strength = 25.0 + waves * 8.0
    wind_obj.field.noise = 3.5 + waves * 1.2

    scene = bpy.context.scene
    target_frame = max(1, min(int(frame), 60))
    scene.frame_start = 1
    scene.frame_end = target_frame

    for current_frame in range(1, target_frame + 1):
        scene.frame_set(current_frame)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    baked_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)

    baked_obj = bpy.data.objects.new("ClothRibbonBaked", baked_mesh)
    baked_obj.matrix_world = obj.matrix_world.copy()
    bpy.context.collection.objects.link(baked_obj)

    bpy.data.objects.remove(wind_obj, do_unlink=True)
    bpy.data.objects.remove(obj, do_unlink=True)

    # Grosor sutil para evitar caras invisibles por backface culling en Roblox.
    bpy.context.view_layer.objects.active = baked_obj
    baked_obj.select_set(True)
    solidify = baked_obj.modifiers.new(name="RibbonSolidify", type="SOLIDIFY")
    solidify.thickness = max(0.015, min(0.08, width * 0.02))
    solidify.offset = 0.0
    bpy.ops.object.modifier_apply(modifier=solidify.name)

    return baked_obj


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = config["output_path"]
    params = config.get("params", {})

    length = max(0.5, float(params.get("length", 8.0)))
    width = max(0.1, float(params.get("width", 2.2)))
    waves = max(1, int(params.get("waves", 3)))
    frame = max(1, int(params.get("frame", 15)))
    tear_amount = max(0.0, min(1.0, float(params.get("tear_amount", 0.25))))
    seed = int(params.get("seed", 42))
    max_triangles = int(params.get("max_triangles", roblox_optimizer.DEFAULT_MAX_TRIANGLES))
    pivot = str(params.get("pivot", "center"))
    raw_target_size = params.get("target_size_studs")
    target_size_studs = float(raw_target_size) if raw_target_size is not None else None
    material_preset = str(params.get("material_preset", "none"))
    primary_color = params.get("primary_color")
    accent_color = params.get("accent_color")
    texture_size = int(params.get("texture_size", 1024))

    roblox_optimizer.clear_scene()
    rng = random.Random(seed)

    ribbon_obj, pin_indices = _create_ribbon_mesh(
        length=length,
        width=width,
        waves=waves,
        tear_amount=tear_amount,
        rng=rng,
    )
    baked_obj = _simulate_and_bake_cloth(
        ribbon_obj,
        pin_indices,
        waves=waves,
        frame=frame,
        width=width,
        rng=rng,
    )

    roblox_optimizer.optimize_and_export(
        baked_obj,
        output_path,
        max_triangles=max_triangles,
        pivot=pivot,
        name="ClothRibbon",
        target_size_studs=target_size_studs,
        material_preset=material_preset,
        primary_color=primary_color,
        accent_color=accent_color,
        texture_size=texture_size,
        seed=seed,
    )


if __name__ == "__main__":
    main()
