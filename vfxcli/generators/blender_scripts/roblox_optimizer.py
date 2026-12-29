"""Utilidad reutilizable y script CLI de Blender 4.x para optimizar y exportar mallas `.glb` a Roblox.

Uso directo como CLI headless:
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb --max-triangles 8000 --pivot bottom
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import bmesh
import bpy
from mathutils import Vector

DEFAULT_MAX_TRIANGLES = 8000
ROBLOX_HARD_TRIANGLE_LIMIT = 9999
VALID_PIVOTS = ("center", "bottom")


def clear_scene() -> None:
    """Limpia todos los objetos y datablocks huérfanos de la escena inicial."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for block_collection in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.metaballs,
        bpy.data.materials,
        bpy.data.textures,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for datablock in list(block_collection):
            if datablock.users == 0:
                block_collection.remove(datablock)


def parse_script_args() -> list[str]:
    """Devuelve los argumentos posteriores a `--` pasados a Blender."""
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def load_config_json() -> dict[str, Any]:
    """Lee el JSON de configuración temporal pasado por `vfxcli.generators.blender_meshes`."""
    args = parse_script_args()
    if not args:
        raise ValueError("Se esperaba la ruta al archivo JSON de configuración después de `--`.")
    config_path = Path(args[0])
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: '{config_path}'.")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _select_only(objects: Iterable[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    selected: list[bpy.types.Object] = []
    for obj in objects:
        if obj is not None and obj.name in bpy.data.objects:
            obj.select_set(True)
            selected.append(obj)
    target_active = active if active is not None else (selected[0] if selected else None)
    if target_active is not None:
        bpy.context.view_layer.objects.active = target_active


def convert_to_mesh(obj: bpy.types.Object) -> bpy.types.Object:
    """Convierte curvas, metaballs, superficies o textos en un objeto de malla real."""
    if obj.type == "MESH":
        return obj
    if obj.type not in ("CURVE", "SURFACE", "FONT", "META"):
        raise ValueError(f"El objeto '{obj.name}' de tipo '{obj.type}' no puede convertirse a malla.")
    _select_only([obj], active=obj)
    bpy.ops.object.convert(target="MESH")
    converted = bpy.context.view_layer.objects.active
    if converted is None or converted.type != "MESH":
        raise RuntimeError(f"No se pudo convertir '{obj.name}' a malla.")
    return converted


def apply_transforms(obj: bpy.types.Object) -> None:
    """Aplica Location, Rotation y Scale al objeto activo."""
    _select_only([obj], active=obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def join_objects(objects: list[bpy.types.Object], name: str = "VFXMesh") -> bpy.types.Object:
    """Convierte a malla y une uno o varios objetos en un único Mesh limpio."""
    mesh_objects: list[bpy.types.Object] = []
    for obj in objects:
        mesh_obj = convert_to_mesh(obj)
        apply_transforms(mesh_obj)
        mesh_objects.append(mesh_obj)

    if not mesh_objects:
        raise ValueError("No hay objetos de malla válidos para optimizar.")

    if len(mesh_objects) == 1:
        merged = mesh_objects[0]
    else:
        _select_only(mesh_objects, active=mesh_objects[0])
        bpy.ops.object.join()
        merged = bpy.context.view_layer.objects.active
        if merged is None:
            raise RuntimeError("Fallo al unir objetos de malla.")

    merged.name = name
    apply_transforms(merged)
    return merged


def set_pivot(obj: bpy.types.Object, pivot: str = "bottom") -> None:
    """Centra el origen del objeto en su centro geométrico (`center`) o en su base (`bottom`)."""
    if pivot not in VALID_PIVOTS:
        raise ValueError(f"Valor de 'pivot' inválido: {pivot!r}. Usa 'center' o 'bottom'.")

    apply_transforms(obj)
    world_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    if not world_corners:
        return

    xs = [c.x for c in world_corners]
    ys = [c.y for c in world_corners]
    zs = [c.z for c in world_corners]

    center_x = 0.5 * (min(xs) + max(xs))
    center_y = 0.5 * (min(ys) + max(ys))
    ref_z = 0.5 * (min(zs) + max(zs)) if pivot == "center" else min(zs)
    offset = Vector((center_x, center_y, ref_z))

    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.translate(bm, verts=bm.verts, vec=-offset)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def count_triangles(obj: bpy.types.Object) -> int:
    """Cuenta con exactitud el número de triángulos de la malla."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def decimate_if_needed(obj: bpy.types.Object, max_triangles: int = DEFAULT_MAX_TRIANGLES) -> int:
    """Aplica modificador `DECIMATE` automáticamente si la malla supera `max_triangles` (< 10,000)."""
    limit = max(64, min(int(max_triangles), ROBLOX_HARD_TRIANGLE_LIMIT))
    tri_count = count_triangles(obj)

    for _ in range(3):
        if tri_count <= limit:
            break
        ratio = max(0.02, min(0.95, (limit * 0.94) / float(tri_count)))
        _select_only([obj], active=obj)
        mod = obj.modifiers.new(name="RobloxDecimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        tri_count = count_triangles(obj)

    return tri_count


def recalculate_normals_outward(obj: bpy.types.Object) -> None:
    """Recalcula normales hacia afuera con `bmesh` y aplica sombreado suave compatible con Blender 4.x."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    poly_count = len(mesh.polygons)
    if poly_count > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * poly_count)
    mesh.update()


def ensure_uvs(obj: bpy.types.Object) -> None:
    """Genera UVs con `smart_project` únicamente si la malla no posee UVs propios."""
    mesh = obj.data
    if len(mesh.uv_layers) > 0:
        return

    mesh.uv_layers.new(name="UVMap")
    _select_only([obj], active=obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")


def export_glb(obj: bpy.types.Object, output_path: Path | str) -> Path:
    """Exporta únicamente `obj` a formato glTF binario (`.glb`) con eje +Y arriba para Roblox."""
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    _select_only([obj], active=obj)
    bpy.ops.export_scene.gltf(
        filepath=str(target),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
    )
    return target


def optimize_and_export(
    objects: bpy.types.Object | list[bpy.types.Object],
    output_path: Path | str,
    *,
    max_triangles: int = DEFAULT_MAX_TRIANGLES,
    pivot: str = "bottom",
    name: str = "VFXMesh",
) -> bpy.types.Object:
    """Pipeline completo: convierte, une, aplica transformaciones, centra pivote, decima, UVs y exporta `.glb`."""
    obj_list = [objects] if isinstance(objects, bpy.types.Object) else list(objects)
    mesh_obj = join_objects(obj_list, name=name)
    set_pivot(mesh_obj, pivot=pivot)
    decimate_if_needed(mesh_obj, max_triangles=max_triangles)
    recalculate_normals_outward(mesh_obj)
    ensure_uvs(mesh_obj)
    export_glb(mesh_obj, output_path)
    return mesh_obj


def _import_mesh_file(input_path: Path) -> list[bpy.types.Object]:
    """Importa `.glb`/`.gltf`, `.obj` o `.fbx` en la escena vacía y devuelve los objetos geométricos."""
    suffix = input_path.suffix.lower()
    before = set(bpy.data.objects.keys())

    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(input_path))
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(input_path))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(input_path))
    else:
        raise ValueError(f"Formato de entrada no soportado para optimización: '{suffix}'.")

    imported = [
        bpy.data.objects[name]
        for name in bpy.data.objects.keys()
        if name not in before and bpy.data.objects[name].type in ("MESH", "CURVE", "SURFACE", "META")
    ]
    if not imported:
        raise RuntimeError(f"No se encontraron mallas importables dentro de '{input_path}'.")
    return imported


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        prog="roblox_optimizer.py",
        description="Optimiza una malla 3D para Roblox (< 10,000 tris, UVs, normales y pivote) y exporta .glb.",
    )
    parser.add_argument("input_path", help="Ruta al archivo de entrada (.glb, .gltf, .obj o .fbx).")
    parser.add_argument("output_path", help="Ruta del archivo .glb optimizado de salida.")
    parser.add_argument(
        "--max-triangles",
        type=int,
        default=DEFAULT_MAX_TRIANGLES,
        help=f"Límite máximo de triángulos (por defecto {DEFAULT_MAX_TRIANGLES}, tope 9999).",
    )
    parser.add_argument(
        "--pivot",
        choices=VALID_PIVOTS,
        default="bottom",
        help="Posición del origen: 'bottom' (base) o 'center' (centro geométrico).",
    )
    args = parser.parse_args(parse_script_args())

    input_file = Path(args.input_path).resolve()
    if not input_file.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de entrada: '{input_file}'.")

    clear_scene()
    imported_objs = _import_mesh_file(input_file)
    optimize_and_export(
        imported_objs,
        args.output_path,
        max_triangles=args.max_triangles,
        pivot=args.pivot,
        name=input_file.stem,
    )


if __name__ == "__main__":
    _cli_main()
