"""Utilidad reutilizable y script CLI de Blender 4.x para optimizar, calibrar escala, hornear PBR y exportar `.glb` a Roblox.

Uso directo como CLI headless:
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb --max-triangles 8000 --pivot bottom --target-size-studs 12.0
    blender --background --factory-startup --python roblox_optimizer.py -- input.glb output.glb --material-preset obsidian_veins
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import bmesh
import bpy
from mathutils import Vector
import numpy as np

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
        "bump_strength": 0.65,
        "edge_brighten": 0.14,
        "accent_in_crevices": 0.85,
        "accent_in_veins": 0.90,
        "has_alpha": False,
        "alpha_mode": "OPAQUE",
    },
    "tattered_shadow": {
        "primary": "#12141A",
        "accent": "#4A5160",
        "metallic": 0.0,
        "roughness_min": 0.76,
        "roughness_max": 0.96,
        "vein_scale": 6.5,
        "noise_scale": 8.0,
        "bump_strength": 0.45,
        "edge_brighten": 0.28,
        "accent_in_crevices": 0.25,
        "accent_in_veins": 0.45,
        "has_alpha": True,
        "alpha_mode": "BLEND",
    },
    "bone_porcelain": {
        "primary": "#D9D0C2",
        "accent": "#2A211F",
        "metallic": 0.0,
        "roughness_min": 0.22,
        "roughness_max": 0.48,
        "vein_scale": 11.5,
        "noise_scale": 6.0,
        "bump_strength": 0.52,
        "edge_brighten": 0.10,
        "accent_in_crevices": 0.78,
        "accent_in_veins": 0.82,
        "has_alpha": False,
        "alpha_mode": "OPAQUE",
    },
    "cursed_gold": {
        "primary": "#B89238",
        "accent": "#1C1711",
        "metallic": 0.85,
        "roughness_min": 0.24,
        "roughness_max": 0.68,
        "vein_scale": 7.5,
        "noise_scale": 7.0,
        "bump_strength": 0.58,
        "edge_brighten": 0.22,
        "accent_in_crevices": 0.82,
        "accent_in_veins": 0.65,
        "has_alpha": False,
        "alpha_mode": "OPAQUE",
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


def scale_to_target_size(obj: bpy.types.Object, target_size_studs: float) -> float:
    """Escala uniformemente la malla para que su dimensión máxima del bounding box iguale `target_size_studs`."""
    target = float(target_size_studs)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError(f"'target_size_studs' debe ser un número finito mayor que 0 (recibido: {target_size_studs!r}).")

    apply_transforms(obj)
    world_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    if not world_corners:
        return 1.0

    xs = [c.x for c in world_corners]
    ys = [c.y for c in world_corners]
    zs = [c.z for c in world_corners]
    max_dim = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    if max_dim <= 1e-6:
        return 1.0

    factor = target / max_dim
    obj.scale = Vector((factor, factor, factor))
    apply_transforms(obj)
    return factor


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
    scene.render.bake.normal_space = "TANGENT"

    using_gpu = False
    try:
        cycles_addon = bpy.context.preferences.addons.get("cycles")
        if cycles_addon is not None:
            prefs = cycles_addon.preferences
            device_order = ("CUDA", "OPTIX") if sys.platform != "darwin" else ("METAL",)
            for device_type in device_order:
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


def _merge_alpha_into_color_image(color_img: bpy.types.Image, alpha_img: bpy.types.Image) -> None:
    """Combina el canal R de `alpha_img` como canal Alpha de `color_img` (RGBA) antes de empaquetar."""
    w, h = color_img.size[0], color_img.size[1]
    n_pixels = w * h
    c_buf = np.empty(n_pixels * 4, dtype=np.float32)
    a_buf = np.empty(n_pixels * 4, dtype=np.float32)
    color_img.pixels.foreach_get(c_buf)
    alpha_img.pixels.foreach_get(a_buf)

    c_rgba = c_buf.reshape((n_pixels, 4))
    a_rgba = a_buf.reshape((n_pixels, 4))
    c_rgba[:, 3] = np.clip(a_rgba[:, 0], 0.0, 1.0)
    color_img.pixels.foreach_set(c_rgba.ravel())


def _configure_material_alpha_mode(mat: bpy.types.Material, alpha_mode: str) -> None:
    """Configura transparencia (`BLEND` o `CLIP`) de forma compatible con Blender 4.2 y 5.x + glTF."""
    mode = alpha_mode.upper()
    if mode not in ("BLEND", "CLIP"):
        return
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = mode
        except Exception:
            pass
    if mode == "CLIP" and hasattr(mat, "alpha_threshold"):
        try:
            mat.alpha_threshold = 0.45
        except Exception:
            pass
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED" if mode == "BLEND" else "DITHERED"
        except Exception:
            pass


def bake_pbr_material(
    obj: bpy.types.Object,
    *,
    material_preset: str = "none",
    primary_color: Any = None,
    accent_color: Any = None,
    texture_size: int = 1024,
    seed: int = 42,
    samples: int = 16,
    enable_alpha: Optional[bool] = None,
    alpha_mode: Optional[str] = None,
) -> bool:
    """Hornea mapas PBR (Color + Alpha opcional, Roughness y Normal Map Tangent Space) en Cycles y los empaqueta en `.glb`."""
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
    bake_alpha = bool(cfg["has_alpha"]) if enable_alpha is None else bool(enable_alpha)
    resolved_alpha_mode = (alpha_mode or str(cfg.get("alpha_mode", "BLEND"))).upper()

    # UVs sin solapamiento entre islas para un bakeo limpio de Color, Roughness, Normal y Alpha.
    ensure_uvs(obj, force_unwrap=True)
    scene = bpy.context.scene
    used_gpu = configure_cycles_bake_device(scene, samples=samples)
    print(
        f"[cycles_bake] preset={preset} size={tex_dim} samples={samples} "
        f"normal=True alpha={bake_alpha}({resolved_alpha_mode}) gpu={used_gpu}"
    )

    # 1) Material procedural temporal con AO, Geometry(Pointiness), Noise, Voronoi y Bump.
    src_mat = bpy.data.materials.new(name=f"Procedural_{preset}")
    src_mat.use_nodes = True
    nt = src_mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.inputs["Strength"].default_value = 1.0

    # Principled BSDF temporal para hornear Normal Map desde los nodos de Bump.
    src_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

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

    base_edge_mix = nt.nodes.new("ShaderNodeMix")
    base_edge_mix.data_type = "RGBA"
    base_edge_mix.inputs[6].default_value = (primary_rgb[0], primary_rgb[1], primary_rgb[2], 1.0)
    base_edge_mix.inputs[7].default_value = (edge_rgb[0], edge_rgb[1], edge_rgb[2], 1.0)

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

    # Relieve procedural (Noise - grietas Voronoi) -> Bump -> Normal Map Tangent Space.
    height_sub = nt.nodes.new("ShaderNodeMath")
    height_sub.operation = "SUBTRACT"

    vein_depth = nt.nodes.new("ShaderNodeMath")
    vein_depth.operation = "MULTIPLY"
    vein_depth.inputs[1].default_value = 0.65

    bump_node = nt.nodes.new("ShaderNodeBump")
    bump_node.inputs["Strength"].default_value = float(cfg["bump_strength"])
    bump_node.inputs["Distance"].default_value = 0.08

    # Máscara procedural de desgarros/jirones para presets con canal Alpha (`tattered_shadow`).
    tear_noise = nt.nodes.new("ShaderNodeTexNoise")
    tear_noise.inputs["Scale"].default_value = 4.5
    tear_noise.inputs["Detail"].default_value = 6.0
    tear_noise.inputs["Roughness"].default_value = 0.68
    tear_noise.inputs["Distortion"].default_value = 0.65

    alpha_combine = nt.nodes.new("ShaderNodeMath")
    alpha_combine.operation = "SUBTRACT"

    edge_fray_mul = nt.nodes.new("ShaderNodeMath")
    edge_fray_mul.operation = "MULTIPLY"
    edge_fray_mul.inputs[1].default_value = 0.48

    alpha_ramp = nt.nodes.new("ShaderNodeMapRange")
    alpha_ramp.clamp = True
    alpha_ramp.inputs["From Min"].default_value = 0.22
    alpha_ramp.inputs["From Max"].default_value = 0.56
    alpha_ramp.inputs["To Min"].default_value = 0.0
    alpha_ramp.inputs["To Max"].default_value = 1.0

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise_node.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], voronoi_node.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tear_noise.inputs["Vector"])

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

    nt.links.new(vein_map.outputs["Result"], vein_depth.inputs[0])
    nt.links.new(noise_node.outputs["Fac"], height_sub.inputs[0])
    nt.links.new(vein_depth.outputs["Value"], height_sub.inputs[1])
    nt.links.new(height_sub.outputs["Value"], bump_node.inputs["Height"])
    nt.links.new(bump_node.outputs["Normal"], src_bsdf.inputs["Normal"])

    nt.links.new(pointy_map.outputs["Result"], edge_fray_mul.inputs[0])
    nt.links.new(tear_noise.outputs["Fac"], alpha_combine.inputs[0])
    nt.links.new(edge_fray_mul.outputs["Value"], alpha_combine.inputs[1])
    nt.links.new(alpha_combine.outputs["Value"], alpha_ramp.inputs["Value"])

    # Imágenes destino para Cycles Bake (Color RGBA si hay alpha, Roughness Non-Color, Normal Non-Color).
    color_img = bpy.data.images.new(
        name=f"{obj.name}_{preset}_Color",
        width=tex_dim,
        height=tex_dim,
        alpha=bake_alpha,
    )
    color_img.colorspace_settings.name = "sRGB"

    rough_img = bpy.data.images.new(
        name=f"{obj.name}_{preset}_Roughness",
        width=tex_dim,
        height=tex_dim,
        alpha=False,
    )
    rough_img.colorspace_settings.name = "Non-Color"

    normal_img = bpy.data.images.new(
        name=f"{obj.name}_{preset}_Normal",
        width=tex_dim,
        height=tex_dim,
        alpha=False,
    )
    normal_img.colorspace_settings.name = "Non-Color"

    alpha_tmp_img: Optional[bpy.types.Image] = None
    alpha_target = None
    if bake_alpha:
        alpha_tmp_img = bpy.data.images.new(
            name=f"{obj.name}_{preset}_AlphaTmp",
            width=tex_dim,
            height=tex_dim,
            alpha=False,
        )
        alpha_tmp_img.colorspace_settings.name = "Non-Color"
        alpha_target = nt.nodes.new("ShaderNodeTexImage")
        alpha_target.image = alpha_tmp_img

    color_target = nt.nodes.new("ShaderNodeTexImage")
    color_target.image = color_img
    rough_target = nt.nodes.new("ShaderNodeTexImage")
    rough_target.image = rough_img
    normal_target = nt.nodes.new("ShaderNodeTexImage")
    normal_target.image = normal_img

    obj.data.materials.clear()
    obj.data.materials.append(src_mat)
    _select_only([obj], active=obj)

    # 2) Bake de mapa de Color (vía EMIT para precisión exacta en metales y dielectrics).
    nt.links.new(final_color_mix.outputs[2], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
    nt.nodes.active = color_target
    bpy.ops.object.bake(type="EMIT")

    # 2b) Bake de canal Alpha (jirones/desgarros orgánicos) y fusión en el canal alfa de Color.
    if bake_alpha and alpha_tmp_img is not None and alpha_target is not None:
        for link in list(emit_node.inputs["Color"].links):
            nt.links.remove(link)
        nt.links.new(alpha_ramp.outputs["Result"], emit_node.inputs["Color"])
        nt.nodes.active = alpha_target
        bpy.ops.object.bake(type="EMIT")
        _merge_alpha_into_color_image(color_img, alpha_tmp_img)

    color_img.pack()

    # 3) Bake de mapa de Roughness.
    for link in list(emit_node.inputs["Color"].links):
        nt.links.remove(link)
    nt.links.new(rough_range.outputs["Result"], emit_node.inputs["Color"])
    nt.nodes.active = rough_target
    bpy.ops.object.bake(type="EMIT")
    rough_img.pack()

    # 4) Bake de Normal Map en espacio tangente (`NORMAL`, Tangent Space, Non-Color).
    for link in list(out_node.inputs["Surface"].links):
        nt.links.remove(link)
    nt.links.new(src_bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    nt.nodes.active = normal_target
    bpy.ops.object.bake(type="NORMAL")
    normal_img.pack()

    # 5) Material PBR final limpio conectado únicamente a las texturas empaquetadas.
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

    b_norm_tex = bnt.nodes.new("ShaderNodeTexImage")
    b_norm_tex.image = normal_img

    b_norm_map = bnt.nodes.new("ShaderNodeNormalMap")
    b_norm_map.space = "TANGENT"
    b_norm_map.inputs["Strength"].default_value = 1.0

    bnt.links.new(b_color.outputs["Color"], bsdf.inputs["Base Color"])
    if bake_alpha:
        bnt.links.new(b_color.outputs["Alpha"], bsdf.inputs["Alpha"])
        _configure_material_alpha_mode(baked_mat, resolved_alpha_mode)
    bnt.links.new(b_rough.outputs["Color"], bsdf.inputs["Roughness"])
    bnt.links.new(b_norm_tex.outputs["Color"], b_norm_map.inputs["Color"])
    bnt.links.new(b_norm_map.outputs["Normal"], bsdf.inputs["Normal"])
    bnt.links.new(bsdf.outputs["BSDF"], b_out.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(baked_mat)
    if src_mat.users == 0:
        bpy.data.materials.remove(src_mat)
    if alpha_tmp_img is not None and alpha_tmp_img.users == 0:
        bpy.data.images.remove(alpha_tmp_img)

    return True


def object_has_image_textures(obj: bpy.types.Object) -> bool:
    """Detecta si algún material del objeto ya posee texturas de imagen pintadas (p. ej. de Hunyuan3D/Tripo/Meshy)."""
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                return True
    return False


def bake_multimaterial_pbr(
    obj: bpy.types.Object,
    *,
    texture_size: int = 1024,
    material_name: str = "RobloxHardSurfacePBR",
) -> bool:
    """Hornea múltiples materiales Principled BSDF (cuero, hierro, latón, madera) en un atlas PBR limpio.

    Preserva estrictamente la separación de BaseColor, Metallic, Roughness y Normal por cada parte
    usando `EMIT` para albedo/metallic/roughness (evitando que los metales queden negros en DIFFUSE)
    y `NORMAL` en espacio tangente para el micro-relieve de cada material.
    """
    mats = [m for m in obj.data.materials if m is not None and m.use_nodes and m.node_tree is not None]
    if not mats:
        return False

    tex_res = max(256, min(2048, int(texture_size)))
    scene = bpy.context.scene
    configure_cycles_bake_device(scene, samples=16)

    # Garantiza UVs limpios sin solapamiento para el atlas multi-material.
    _select_only([obj], active=obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")

    color_img = bpy.data.images.new(f"{material_name}_BaseColor", width=tex_res, height=tex_res, alpha=False)
    color_img.colorspace_settings.name = "sRGB"

    rough_img = bpy.data.images.new(f"{material_name}_Roughness", width=tex_res, height=tex_res, alpha=False)
    rough_img.colorspace_settings.name = "Non-Color"

    metal_img = bpy.data.images.new(f"{material_name}_Metallic", width=tex_res, height=tex_res, alpha=False)
    metal_img.colorspace_settings.name = "Non-Color"

    normal_img = bpy.data.images.new(f"{material_name}_Normal", width=tex_res, height=tex_res, alpha=False)
    normal_img.colorspace_settings.name = "Non-Color"

    # Prepara nodos auxiliares (Emission temporal + Image Texture destino) en cada material fuente.
    mat_helpers: list[tuple[bpy.types.Material, Any, Any, Any, Any]] = []
    for mat in mats:
        nt = mat.node_tree
        assert nt is not None
        out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        bsdf_node = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if out_node is None or bsdf_node is None:
            continue
        emit_node = nt.nodes.new("ShaderNodeEmission")
        emit_node.inputs["Strength"].default_value = 1.0
        target_tex = nt.nodes.new("ShaderNodeTexImage")
        mat_helpers.append((mat, nt, out_node, bsdf_node, (emit_node, target_tex)))

    def _wire_channel_to_emit(channel_name: str, target_img: bpy.types.Image) -> None:
        for _mat, nt, out_node, bsdf_node, (emit_node, target_tex) in mat_helpers:
            target_tex.image = target_img
            nt.nodes.active = target_tex
            for link in list(emit_node.inputs["Color"].links):
                nt.links.remove(link)
            inp = bsdf_node.inputs[channel_name]
            if inp.is_linked:
                src_socket = inp.links[0].from_socket
                nt.links.new(src_socket, emit_node.inputs["Color"])
            else:
                val = inp.default_value
                if isinstance(val, (float, int)):
                    fv = float(val)
                    emit_node.inputs["Color"].default_value = (fv, fv, fv, 1.0)
                else:
                    emit_node.inputs["Color"].default_value = (float(val[0]), float(val[1]), float(val[2]), 1.0)
            for link in list(out_node.inputs["Surface"].links):
                nt.links.remove(link)
            nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    _select_only([obj], active=obj)

    # 1) BaseColor
    _wire_channel_to_emit("Base Color", color_img)
    bpy.ops.object.bake(type="EMIT")
    color_img.pack()

    # 2) Roughness
    _wire_channel_to_emit("Roughness", rough_img)
    bpy.ops.object.bake(type="EMIT")
    rough_img.pack()

    # 3) Metallic
    _wire_channel_to_emit("Metallic", metal_img)
    bpy.ops.object.bake(type="EMIT")
    metal_img.pack()

    # 4) Normal Map (Tangent Space) restaurando cada Principled BSDF original.
    for _mat, nt, out_node, bsdf_node, (_emit_node, target_tex) in mat_helpers:
        target_tex.image = normal_img
        nt.nodes.active = target_tex
        for link in list(out_node.inputs["Surface"].links):
            nt.links.remove(link)
        nt.links.new(bsdf_node.outputs["BSDF"], out_node.inputs["Surface"])
    bpy.ops.object.bake(type="NORMAL")
    normal_img.pack()

    # 5) Un único material PBR limpio para el glTF/Roblox SurfaceAppearance.
    final_mat = bpy.data.materials.new(name=material_name)
    final_mat.use_nodes = True
    fnt = final_mat.node_tree
    assert fnt is not None
    fnt.nodes.clear()

    f_out = fnt.nodes.new("ShaderNodeOutputMaterial")
    f_bsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")

    f_color = fnt.nodes.new("ShaderNodeTexImage")
    f_color.image = color_img

    f_metal = fnt.nodes.new("ShaderNodeTexImage")
    f_metal.image = metal_img

    f_rough = fnt.nodes.new("ShaderNodeTexImage")
    f_rough.image = rough_img

    f_norm_tex = fnt.nodes.new("ShaderNodeTexImage")
    f_norm_tex.image = normal_img

    f_norm_map = fnt.nodes.new("ShaderNodeNormalMap")
    f_norm_map.space = "TANGENT"
    f_norm_map.inputs["Strength"].default_value = 1.0

    fnt.links.new(f_color.outputs["Color"], f_bsdf.inputs["Base Color"])
    fnt.links.new(f_metal.outputs["Color"], f_bsdf.inputs["Metallic"])
    fnt.links.new(f_rough.outputs["Color"], f_bsdf.inputs["Roughness"])
    fnt.links.new(f_norm_tex.outputs["Color"], f_norm_map.inputs["Color"])
    fnt.links.new(f_norm_map.outputs["Normal"], f_bsdf.inputs["Normal"])
    fnt.links.new(f_bsdf.outputs["BSDF"], f_out.inputs["Surface"])

    old_mats = list(obj.data.materials)
    obj.data.materials.clear()
    obj.data.materials.append(final_mat)
    for old_m in old_mats:
        if old_m is not None and old_m.users == 0:
            bpy.data.materials.remove(old_m)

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
    target_size_studs: Optional[float] = None,
    material_preset: str = "none",
    primary_color: Any = None,
    accent_color: Any = None,
    texture_size: int = 1024,
    seed: int = 42,
    preserve_existing_textures: bool = True,
) -> bpy.types.Object:
    """Pipeline completo: une, calibra escala en studs, centra pivote, decima, UVs, bake PBR+Normal+Alpha y exporta `.glb`.

    Si `preserve_existing_textures=True` (defecto), NUNCA sobrescribe una textura pintada existente
    (por ejemplo generada por Hunyuan3D-2 / Tripo / Meshy) con un preset de ruido procedural.
    """
    obj_list = [objects] if isinstance(objects, bpy.types.Object) else list(objects)
    mesh_obj = join_objects(obj_list, name=name)
    if target_size_studs is not None:
        scale_to_target_size(mesh_obj, target_size_studs)
    set_pivot(mesh_obj, pivot=pivot)
    decimate_if_needed(mesh_obj, max_triangles=max_triangles)
    recalculate_normals_outward(mesh_obj)
    ensure_uvs(mesh_obj)

    if str(material_preset or "none").strip().lower() != "none":
        if preserve_existing_textures and object_has_image_textures(mesh_obj):
            print(
                f"[roblox_optimizer] Conservando texturas pintadas existentes en '{name}'; "
                f"se omite preset procedural '{material_preset}'."
            )
        else:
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
        description="Optimiza una malla 3D para Roblox (< 10,000 tris, escala exacta en studs, UVs, PBR+Normal) y exporta .glb.",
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
        "--target-size-studs",
        type=float,
        default=None,
        help="Escala uniformemente la malla para que su dimensión máxima coincida con este tamaño en studs.",
    )
    parser.add_argument(
        "--material-preset",
        choices=VALID_MATERIAL_PRESETS,
        default="none",
        help="Preset PBR procedural a hornear en Cycles (Color, Roughness, Normal, Alpha) y empaquetar en .glb.",
    )
    parser.add_argument("--primary-color", default=None, help="Color base opcional (#RRGGBB) para material_preset.")
    parser.add_argument("--accent-color", default=None, help="Color acento opcional (#RRGGBB) para grietas/vetas.")
    parser.add_argument("--texture-size", type=int, default=1024, help="Resolución de textura PBR horneada (defecto: 1024).")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista para ruido procedural PBR.")
    parser.add_argument(
        "--force-material-preset",
        action="store_true",
        help="Permite sobrescribir texturas de imagen existentes con --material-preset (por defecto se preservan).",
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
        target_size_studs=args.target_size_studs,
        material_preset=args.material_preset,
        primary_color=args.primary_color,
        accent_color=args.accent_color,
        texture_size=args.texture_size,
        seed=args.seed,
        preserve_existing_textures=not args.force_material_preset,
    )


if __name__ == "__main__":
    _cli_main()
