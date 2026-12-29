"""Utilidad reutilizable y script CLI de Blender 4.x para optimizar, hornear PBR y exportar `.glb` a Roblox.

Uso directo como CLI headless:
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb --max-triangles 8000 --pivot bottom
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb --material-preset obsidian_veins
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
VALID_MATERIAL_PRESETS = ("none", "obsidian_veins", "tattered_shadow", "bone_porcelain", "cursed_gold")

_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "obsidian_veins": {
        "primary": "#0C0D12",
        "accent": "#B80E24",
        "metallic": 0.12,
        "roughness_min": 0.18,
        "roughness_max": 0.52,
        "vein_scale": 9.5,
        "noise_scale": 5.5,
        "edge_brighten": 0.14,
        "accent_in_crevices": 0.85,
        "accent_in_veins": 0.90,
    },
    "tattered_shadow": {
        "primary": "#12141A",
        "accent": "#4A5160",
        "metallic": 0.0,
        "roughness_min": 0.76,
        "roughness_max": 0.96,
        "vein_scale": 6.5,
        "noise_scale": 8.0,
        "edge_brighten": 0.28,
        "accent_in_crevices": 0.25,
        "accent_in_veins": 0.45,
    },
    "bone_porcelain": {
        "primary": "#D9D0C2",
        "accent": "#2A211F",
        "metallic": 0.0,
        "roughness_min": 0.22,
        "roughness_max": 0.48,
        "vein_scale": 11.5,
        "noise_scale": 6.0,
        "edge_brighten": 0.10,
        "accent_in_crevices": 0.78,
        "accent_in_veins": 0.82,
    },
    "cursed_gold": {
        "primary": "#B89238",
        "accent": "#1C1711",
        "metallic": 0.85,
        "roughness_min": 0.24,
        "roughness_max": 0.68,
        "vein_scale": 7.5,
        "noise_scale": 7.0,
        "edge_brighten": 0.22,
        "accent_in_crevices": 0.82,
        "accent_in_veins": 0.65,
    },
}


def _srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def parse_color_linear(value: Any, fallback_hex: str) -> tuple[float, float, float]:
    """Convierte `#RRGGBB`, `#RGB` o `[r, g, b]` (0-255) a RGB lineal `(0..1)`."""
    raw = fallback_hex if value is None else value
    if isinstance(raw, str):
        text = raw.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) == 6:
            try:
                return (
                    _srgb_to_linear(int(text[0:2], 16) / 255.0),
                    _srgb_to_linear(int(text[2:4], 16) / 255.0),
                    _srgb_to_linear(int(text[4:6], 16) / 255.0),
                )
            except ValueError:
                pass
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            return (
                _srgb_to_linear(max(0.0, min(1.0, float(raw[0]) / 255.0))),
                _srgb_to_linear(max(0.0, min(1.0, float(raw[1]) / 255.0))),
                _srgb_to_linear(max(0.0, min(1.0, float(raw[2]) / 255.0))),
            )
        except (TypeError, ValueError):
            pass
    if value is not None:
        return parse_color_linear(None, fallback_hex)
    return (0.05, 0.05, 0.07)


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
        bpy.data.images,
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


def ensure_uvs(obj: bpy.types.Object, *, force_unwrap: bool = False) -> None:
    """Genera UVs con `smart_project` si la malla no posee UVs propios o si `force_unwrap=True`."""
    mesh = obj.data
    if len(mesh.uv_layers) > 0 and not force_unwrap:
        return

    if len(mesh.uv_layers) == 0:
        mesh.uv_layers.new(name="UVMap")

    _select_only([obj], active=obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.03)
    bpy.ops.object.mode_set(mode="OBJECT")


def configure_cycles_bake_device(scene: bpy.types.Scene, *, samples: int = 16) -> bool:
    """Configura Cycles con CUDA GPU (fallback automático a CPU) para bakeo PBR ultrarrápido."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = max(4, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.max_bounces = 2
    scene.render.bake.margin = 4
    scene.render.bake.use_clear = True

    using_gpu = False
    try:
        cycles_addon = bpy.context.preferences.addons.get("cycles")
        if cycles_addon is not None:
            prefs = cycles_addon.preferences
            for device_type in ("CUDA", "OPTIX", "HIP", "METAL"):
                try:
                    prefs.compute_device_type = device_type
                    if hasattr(prefs, "get_devices"):
                        prefs.get_devices()
                    elif hasattr(prefs, "refresh_devices"):
                        prefs.refresh_devices()
                    gpu_devices = [d for d in prefs.devices if d.type == device_type]
                    if gpu_devices:
                        for dev in prefs.devices:
                            dev.use = dev.type == device_type
                        scene.cycles.device = "GPU"
                        using_gpu = True
                        break
                except Exception:
                    continue
    except Exception:
        using_gpu = False

    if not using_gpu:
        scene.cycles.device = "CPU"

    return using_gpu


def bake_pbr_material(
    obj: bpy.types.Object,
    *,
    material_preset: str = "none",
    primary_color: Any = None,
    accent_color: Any = None,
    texture_size: int = 1024,
    seed: int = 42,
    samples: int = 16,
) -> bool:
    """Construye shader procedural (AO + Pointiness + Noise + Voronoi), hornea Color+Roughness en Cycles y empaqueta en `.glb`."""
    preset = str(material_preset or "none").strip().lower()
    if preset == "none" or not preset:
        return False
    if preset not in _PRESET_DEFAULTS:
        valid = ", ".join(VALID_MATERIAL_PRESETS)
        raise ValueError(f"material_preset inválido: {preset!r}. Valores soportados: {valid}.")

    cfg = _PRESET_DEFAULTS[preset]
    primary_rgb = parse_color_linear(primary_color, cfg["primary"])
    accent_rgb = parse_color_linear(accent_color, cfg["accent"])
    edge_rgb = tuple(min(1.0, c + cfg["edge_brighten"]) for c in primary_rgb)
    tex_dim = max(256, min(2048, int(texture_size)))

    # UVs sin solapamiento entre islas para un bakeo limpio sin sangrado.
    ensure_uvs(obj, force_unwrap=True)
    scene = bpy.context.scene
    used_gpu = configure_cycles_bake_device(scene, samples=samples)
    print(f"[cycles_bake] preset={preset} size={tex_dim} samples={samples} gpu={used_gpu}")

    # 1) Material procedural temporal con AO, Geometry(Pointiness), Noise y Voronoi.
    src_mat = bpy.data.materials.new(name=f"Procedural_{preset}")
    src_mat.use_nodes = True
    nt = src_mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.inputs["Strength"].default_value = 1.0

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (
        float(seed % 53) * 0.43,
        float(seed % 37) * 0.61,
        float(seed % 29) * 0.37,
    )

    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 8
    ao_node.inputs["Distance"].default_value = 0.70

    geom_node = nt.nodes.new("ShaderNodeNewGeometry")

    noise_node = nt.nodes.new("ShaderNodeTexNoise")
    noise_node.inputs["Scale"].default_value = float(cfg["noise_scale"])
    noise_node.inputs["Detail"].default_value = 8.0
    noise_node.inputs["Roughness"].default_value = 0.62
    noise_node.inputs["Distortion"].default_value = 0.35

    voronoi_node = nt.nodes.new("ShaderNodeTexVoronoi")
    voronoi_node.feature = "DISTANCE_TO_EDGE"
    voronoi_node.inputs["Scale"].default_value = float(cfg["vein_scale"])

    # Máscara de hendiduras AO (1 en grietas profundas, 0 en zonas expuestas).
    crevice_map = nt.nodes.new("ShaderNodeMapRange")
    crevice_map.clamp = True
    crevice_map.inputs["From Min"].default_value = 0.25
    crevice_map.inputs["From Max"].default_value = 0.88
    crevice_map.inputs["To Min"].default_value = float(cfg["accent_in_crevices"])
    crevice_map.inputs["To Max"].default_value = 0.0

    # Máscara de vetas/grietas afiladas desde Voronoi DISTANCE_TO_EDGE.
    vein_map = nt.nodes.new("ShaderNodeMapRange")
    vein_map.clamp = True
    vein_map.inputs["From Min"].default_value = 0.0
    vein_map.inputs["From Max"].default_value = 0.085
    vein_map.inputs["To Min"].default_value = float(cfg["accent_in_veins"])
    vein_map.inputs["To Max"].default_value = 0.0

    # Máscara de desgaste en aristas desde Geometry(Pointiness).
    pointy_map = nt.nodes.new("ShaderNodeMapRange")
    pointy_map.clamp = True
    pointy_map.inputs["From Min"].default_value = 0.48
    pointy_map.inputs["From Max"].default_value = 0.58
    pointy_map.inputs["To Min"].default_value = 0.0
    pointy_map.inputs["To Max"].default_value = 0.75

    # Mezcla de base + desgaste en aristas + ruido sutil.
    base_edge_mix = nt.nodes.new("ShaderNodeMix")
    base_edge_mix.data_type = "RGBA"
    base_edge_mix.inputs[6].default_value = (primary_rgb[0], primary_rgb[1], primary_rgb[2], 1.0)
    base_edge_mix.inputs[7].default_value = (edge_rgb[0], edge_rgb[1], edge_rgb[2], 1.0)

    # Combina hendiduras AO + vetas Voronoi para aplicar el color acento en grietas.
    accent_mask = nt.nodes.new("ShaderNodeMath")
    accent_mask.operation = "MAXIMUM"
    accent_mask.use_clamp = True

    final_color_mix = nt.nodes.new("ShaderNodeMix")
    final_color_mix.data_type = "RGBA"
    final_color_mix.inputs[7].default_value = (accent_rgb[0], accent_rgb[1], accent_rgb[2], 1.0)

    # Roughness procedural variando entre roughness_min y roughness_max con ruido + AO.
    rough_combine = nt.nodes.new("ShaderNodeMath")
    rough_combine.operation = "MULTIPLY_ADD"
    rough_combine.inputs[1].default_value = 0.65

    rough_range = nt.nodes.new("ShaderNodeMapRange")
    rough_range.clamp = True
    rough_range.inputs["From Min"].default_value = 0.20
    rough_range.inputs["From Max"].default_value = 1.00
    rough_range.inputs["To Min"].default_value = float(cfg["roughness_min"])
    rough_range.inputs["To Max"].default_value = float(cfg["roughness_max"])

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise_node.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], voronoi_node.inputs["Vector"])

    nt.links.new(ao_node.outputs["AO"], crevice_map.inputs["Value"])
    nt.links.new(voronoi_node.outputs["Distance"], vein_map.inputs["Value"])
    nt.links.new(geom_node.outputs["Pointiness"], pointy_map.inputs["Value"])

    nt.links.new(pointy_map.outputs["Result"], base_edge_mix.inputs[0])
    nt.links.new(crevice_map.outputs["Result"], accent_mask.inputs[0])
    nt.links.new(vein_map.outputs["Result"], accent_mask.inputs[1])

    nt.links.new(accent_mask.outputs["Value"], final_color_mix.inputs[0])
    nt.links.new(base_edge_mix.outputs[2], final_color_mix.inputs[6])

    nt.links.new(noise_node.outputs["Fac"], rough_combine.inputs[0])
    nt.links.new(crevice_map.outputs["Result"], rough_combine.inputs[2])
    nt.links.new(rough_combine.outputs["Value"], rough_range.inputs["Value"])

    # Nodos de destino de imagen para bakeo Cycles.
    color_img = bpy.data.images.new(name=f"{obj.name}_{preset}_Color", width=tex_dim, height=tex_dim, alpha=False)
    color_img.colorspace_settings.name = "sRGB"
    rough_img = bpy.data.images.new(name=f"{obj.name}_{preset}_Roughness", width=tex_dim, height=tex_dim, alpha=False)
    rough_img.colorspace_settings.name = "Non-Color"

    color_target = nt.nodes.new("ShaderNodeTexImage")
    color_target.image = color_img
    rough_target = nt.nodes.new("ShaderNodeTexImage")
    rough_target.image = rough_img

    obj.data.materials.clear()
    obj.data.materials.append(src_mat)
    _select_only([obj], active=obj)

    # 2) Bake de mapa de Color (vía EMIT para fidelidad exacta incluso en metales como cursed_gold).
    nt.links.new(final_color_mix.outputs[2], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
    nt.nodes.active = color_target
    bpy.ops.object.bake(type="EMIT")
    color_img.pack()

    # 3) Bake de mapa de Roughness.
    for link in list(emit_node.inputs["Color"].links):
        nt.links.remove(link)
    nt.links.new(rough_range.outputs["Result"], emit_node.inputs["Color"])
    nt.nodes.active = rough_target
    bpy.ops.object.bake(type="EMIT")
    rough_img.pack()

    # 4) Material PBR final limpio conectado únicamente a las texturas empaquetadas.
    baked_mat = bpy.data.materials.new(name=f"RobloxPBR_{preset}")
    baked_mat.use_nodes = True
    bnt = baked_mat.node_tree
    assert bnt is not None
    bnt.nodes.clear()

    b_out = bnt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = bnt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = float(cfg["metallic"])

    b_color = bnt.nodes.new("ShaderNodeTexImage")
    b_color.image = color_img

    b_rough = bnt.nodes.new("ShaderNodeTexImage")
    b_rough.image = rough_img

    bnt.links.new(b_color.outputs["Color"], bsdf.inputs["Base Color"])
    bnt.links.new(b_rough.outputs["Color"], bsdf.inputs["Roughness"])
    bnt.links.new(bsdf.outputs["BSDF"], b_out.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(baked_mat)
    if src_mat.users == 0:
        bpy.data.materials.remove(src_mat)

    return True


def export_glb(obj: bpy.types.Object, output_path: Path | str) -> Path:
    """Exporta únicamente `obj` a formato glTF binario (`.glb`) con eje +Y arriba y texturas PBR empaquetadas."""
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
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    return target


def optimize_and_export(
    objects: bpy.types.Object | list[bpy.types.Object],
    output_path: Path | str,
    *,
    max_triangles: int = DEFAULT_MAX_TRIANGLES,
    pivot: str = "bottom",
    name: str = "VFXMesh",
    material_preset: str = "none",
    primary_color: Any = None,
    accent_color: Any = None,
    texture_size: int = 1024,
    seed: int = 42,
) -> bpy.types.Object:
    """Pipeline completo: convierte, une, aplica transformaciones, centra pivote, decima, UVs, bake PBR opcional y exporta `.glb`."""
    obj_list = [objects] if isinstance(objects, bpy.types.Object) else list(objects)
    mesh_obj = join_objects(obj_list, name=name)
    set_pivot(mesh_obj, pivot=pivot)
    decimate_if_needed(mesh_obj, max_triangles=max_triangles)
    recalculate_normals_outward(mesh_obj)
    ensure_uvs(mesh_obj)

    if str(material_preset or "none").strip().lower() != "none":
        bake_pbr_material(
            mesh_obj,
            material_preset=material_preset,
            primary_color=primary_color,
            accent_color=accent_color,
            texture_size=texture_size,
            seed=seed,
        )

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
        description="Optimiza una malla 3D para Roblox (< 10,000 tris, UVs, normales, pivote, PBR opcional) y exporta .glb.",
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
    parser.add_argument(
        "--material-preset",
        choices=VALID_MATERIAL_PRESETS,
        default="none",
        help="Preset PBR procedural a hornear en Cycles y empaquetar dentro del .glb (defecto: none).",
    )
    parser.add_argument("--primary-color", default=None, help="Color base opcional (#RRGGBB) para material_preset.")
    parser.add_argument("--accent-color", default=None, help="Color acento opcional (#RRGGBB) para grietas/vetas.")
    parser.add_argument("--texture-size", type=int, default=1024, help="Resolución de textura PBR horneada (defecto: 1024).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista para ruido procedural PBR.")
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
        material_preset=args.material_preset,
        primary_color=args.primary_color,
        accent_color=args.accent_color,
        texture_size=args.texture_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    _cli_main()
