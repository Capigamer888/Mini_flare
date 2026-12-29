"""Renderizador headless Blender 4.2+ Cycles GPU (CUDA + fallback CPU) para flipbooks volumétricos RGBA.

Genera hojas de sprites `4x4` u `8x8` (`1024x1024` PNG RGBA con `film_transparent=True` y margen
limpio alfa=0 entre celdas) para Roblox VFX:
- `abyss_smoke`: volumen 3D denso con iluminación lateral y auto-sombreado evolucionando en 16/64 cuadros.
- `energy_vortex`: remolino volumétrico tridimensional con núcleo emisivo y disipación en volutas.
- `ground_fissure_pbr`: plano desplazado con grietas esculpidas e iluminación cenital + emisiva interna.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

import bmesh
import bpy
from mathutils import Vector
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import roblox_optimizer  # noqa: E402


def _parse_color_rgb(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convierte `#RRGGBB`, `#RGB` o `[r, g, b]` (0-255) a RGB lineal `(0..1)` para shaders Cycles."""
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) == 6:
            try:
                srgb = (
                    int(text[0:2], 16) / 255.0,
                    int(text[2:4], 16) / 255.0,
                    int(text[4:6], 16) / 255.0,
                )
                return tuple(_srgb_to_linear(c) for c in srgb)  # type: ignore[return-value]
            except ValueError:
                return default
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            srgb = tuple(max(0.0, min(1.0, float(ch) / 255.0)) for ch in value)
            return tuple(_srgb_to_linear(c) for c in srgb)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return default
    return default


def _srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def configure_cycles_gpu(scene: bpy.types.Scene, *, samples: int = 24, cell_size: int = 256) -> bool:
    """Configura Cycles con GPU CUDA (fallback automático a CPU) y denoising activado."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = cell_size
    scene.render.resolution_y = cell_size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15

    # Mantiene colores y alfa fieles en flipbooks VFX (sin compresión tonal AgX que lava emisivos).
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except Exception:
        pass

    scene.cycles.samples = max(4, int(samples))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.06
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.volume_bounces = 0  # Mantiene auto-sombreado directo de luces sin multiplicar x15 el ray-marching.
    scene.cycles.transparent_max_bounces = 6

    # Denoising activado (OpenImageDenoise compatible en CPU y GPU).
    scene.cycles.use_denoising = True
    for denoiser_name in ("OPENIMAGEDENOISE", "OPTIX"):
        try:
            scene.cycles.denoiser = denoiser_name
            break
        except Exception:
            continue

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

    scene.cycles.volume_step_rate = 0.9 if using_gpu else 2.2
    scene.cycles.volume_max_steps = 48 if using_gpu else 24
    scene.render.use_persistent_data = True

    return using_gpu


def _setup_ortho_camera(scene: bpy.types.Scene, *, ortho_scale: float = 2.4, distance: float = 4.0) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("FlipbookCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.1
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("FlipbookCam", cam_data)
    cam_obj.location = Vector((0.0, 0.0, distance))
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _setup_transparent_world(scene: bpy.types.Scene, *, strength: float = 0.08) -> None:
    world = bpy.data.worlds.new("FlipbookWorld")
    world.use_nodes = True
    nt = world.node_tree
    assert nt is not None
    bg = nt.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.05, 0.06, 0.08, 1.0)
        bg.inputs["Strength"].default_value = strength
    scene.world = world


def _add_area_light(
    name: str,
    location: tuple[float, float, float],
    rotation_deg: tuple[float, float, float],
    *,
    energy: float,
    color: tuple[float, float, float],
    size: float = 2.2,
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.color = color
    light_data.size = size
    light_obj = bpy.data.objects.new(name=name, object_data=light_data)
    light_obj.location = Vector(location)
    light_obj.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    bpy.context.collection.objects.link(light_obj)
    return light_obj


def _cell_border_mask(cell_size: int, hard_margin: float = 0.03, soft_margin: float = 0.11) -> np.ndarray:
    """Máscara suave que fuerza alfa=0 en los bordes de cada celda para cero sangrado."""
    lin = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    edge = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
    t = np.clip((edge - hard_margin) / max(1e-5, soft_margin - hard_margin), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _read_rendered_cell(png_path: Path, cell_size: int) -> np.ndarray:
    """Carga un cuadro RGBA renderizado por Blender como array NumPy `(H, W, 4)` float32 (top-down)."""
    img = bpy.data.images.load(str(png_path), check_existing=False)
    try:
        arr = np.empty(cell_size * cell_size * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        rgba = arr.reshape((cell_size, cell_size, 4))
        # Blender almacena píxeles bottom-up; invertimos verticalmente para ensamblar top-down.
        return np.flipud(rgba).copy()
    finally:
        bpy.data.images.remove(img)


def _save_sheet_rgba(sheet_top_down: np.ndarray, output_path: Path) -> Path:
    """Guarda el flipbook ensamblado `(size, size, 4)` float32 como PNG RGBA mediante `bpy.data.images`."""
    height, width, _ = sheet_top_down.shape
    bottom_up = np.flipud(np.clip(sheet_top_down, 0.0, 1.0)).astype(np.float32)

    out_img = bpy.data.images.new(name="FlipbookOutput", width=width, height=height, alpha=True, float_buffer=False)
    try:
        out_img.colorspace_settings.name = "sRGB"
        out_img.pixels.foreach_set(bottom_up.ravel())
        out_img.filepath_raw = str(output_path.resolve())
        out_img.file_format = "PNG"
        out_img.save()
    finally:
        bpy.data.images.remove(out_img)
    return output_path


def _apply_color_mode_post(cell_rgba: np.ndarray, color_mode: str, border_mask: np.ndarray) -> np.ndarray:
    """Aplica máscara de borde limpia y modo `tintable` si fue solicitado."""
    out = cell_rgba.copy()
    out[..., 3] = np.clip(out[..., 3] * border_mask, 0.0, 1.0)
    if color_mode == "tintable":
        # Conserva el contraste interno de self-shadowing en luminancia blanca/gris limpia.
        lum = (
            0.2126 * out[..., 0]
            + 0.7152 * out[..., 1]
            + 0.0722 * out[..., 2]
        )
        max_lum = float(np.max(lum))
        if max_lum > 1e-4:
            lum = np.clip(0.28 + 0.72 * (lum / max_lum), 0.0, 1.0)
        out[..., 0] = lum
        out[..., 1] = lum
        out[..., 2] = lum
    return out


# =============================================================================
# PATRÓN 1: `abyss_smoke` — Volumen 3D denso con self-shadowing e iluminación lateral
# =============================================================================
def _build_abyss_smoke_scene(
    scene: bpy.types.Scene,
    params: dict[str, Any],
    *,
    seed: int,
) -> Any:
    _setup_transparent_world(scene, strength=0.06)
    _setup_ortho_camera(scene, ortho_scale=2.35, distance=4.2)

    primary = _parse_color_rgb(params.get("primary_color"), (0.12, 0.13, 0.16))
    secondary = _parse_color_rgb(params.get("secondary_color"), (0.02, 0.02, 0.03))
    density_scale = float(params.get("density", 14.0))
    turbulence = float(params.get("turbulence", 0.65))

    # Iluminación lateral dramática para volumen real y auto-sombreado interno.
    _add_area_light("SmokeKeyLight", (2.6, 1.8, 2.2), (38.0, 42.0, 0.0), energy=180.0, color=(0.82, 0.88, 1.0), size=1.8)
    _add_area_light("SmokeRimLight", (-2.4, -1.6, 1.4), (-35.0, -48.0, 0.0), energy=65.0, color=(0.45, 0.50, 0.62), size=2.4)

    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))
    domain = bpy.context.active_object
    assert domain is not None
    domain.name = "AbyssSmokeDomain"

    mat = bpy.data.materials.new("AbyssSmokeMat")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    vol_node = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol_node.inputs["Color"].default_value = (primary[0], primary[1], primary[2], 1.0)
    vol_node.inputs["Anisotropy"].default_value = 0.25
    vol_node.inputs["Absorption Color"].default_value = (secondary[0], secondary[1], secondary[2], 1.0)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    noise_main = nt.nodes.new("ShaderNodeTexNoise")
    noise_main.noise_dimensions = "3D"
    noise_main.inputs["Scale"].default_value = 1.85 + turbulence * 0.9
    noise_main.inputs["Detail"].default_value = 4.0
    noise_main.inputs["Roughness"].default_value = 0.56
    noise_main.inputs["Distortion"].default_value = 0.35 + turbulence * 0.30

    # Radio desde el centro para envolvente esférica limpia (sin tocar bordes del cubo).
    vec_len = nt.nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"

    radial_map = nt.nodes.new("ShaderNodeMapRange")
    radial_map.clamp = True
    radial_map.inputs["From Min"].default_value = 0.15
    radial_map.inputs["From Max"].default_value = 0.86
    radial_map.inputs["To Min"].default_value = 1.0
    radial_map.inputs["To Max"].default_value = 0.0

    # Cavidad interna que se ahueca al final para disipación orgánica.
    hollow_map = nt.nodes.new("ShaderNodeMapRange")
    hollow_map.clamp = True
    hollow_map.inputs["From Min"].default_value = 0.0
    hollow_map.inputs["From Max"].default_value = 0.30
    hollow_map.inputs["To Min"].default_value = 1.0
    hollow_map.inputs["To Max"].default_value = 1.0

    sub_erode = nt.nodes.new("ShaderNodeMath")
    sub_erode.operation = "SUBTRACT"
    sub_erode.use_clamp = True
    sub_erode.inputs[1].default_value = 0.28

    mul_radial = nt.nodes.new("ShaderNodeMath")
    mul_radial.operation = "MULTIPLY"

    mul_hollow = nt.nodes.new("ShaderNodeMath")
    mul_hollow.operation = "MULTIPLY"

    mul_density = nt.nodes.new("ShaderNodeMath")
    mul_density.operation = "MULTIPLY"
    mul_density.inputs[1].default_value = density_scale

    # Gradiente de color entre humo denso y borde sombrío.
    color_mix = nt.nodes.new("ShaderNodeMix")
    color_mix.data_type = "RGBA"
    color_mix.inputs[6].default_value = (secondary[0], secondary[1], secondary[2], 1.0)
    color_mix.inputs[7].default_value = (primary[0], primary[1], primary[2], 1.0)

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise_main.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], vec_len.inputs[0])
    nt.links.new(vec_len.outputs["Value"], radial_map.inputs["Value"])
    nt.links.new(vec_len.outputs["Value"], hollow_map.inputs["Value"])

    nt.links.new(noise_main.outputs["Fac"], sub_erode.inputs[0])
    nt.links.new(sub_erode.outputs["Value"], mul_radial.inputs[0])
    nt.links.new(radial_map.outputs["Result"], mul_radial.inputs[1])
    nt.links.new(mul_radial.outputs["Value"], mul_hollow.inputs[0])
    nt.links.new(hollow_map.outputs["Result"], mul_hollow.inputs[1])
    nt.links.new(mul_hollow.outputs["Value"], mul_density.inputs[0])

    nt.links.new(noise_main.outputs["Fac"], color_mix.inputs[0])
    nt.links.new(color_mix.outputs[2], vol_node.inputs["Color"])
    nt.links.new(mul_density.outputs["Value"], vol_node.inputs["Density"])
    nt.links.new(vol_node.outputs["Volume"], out_node.inputs["Volume"])

    if hasattr(mat, "cycles") and hasattr(mat.cycles, "volume_step_rate"):
        mat.cycles.volume_step_rate = 1.5 if scene.cycles.device == "GPU" else 3.5

    domain.data.materials.append(mat)
    seed_offset = float(seed % 100) * 0.37

    def update_frame(t: float) -> None:
        # Expansión del volumen desde nube compacta -> masa turbulenta -> disipación en volutas.
        outer_r = 0.42 + 0.50 * (t ** 0.65)
        radial_map.inputs["From Min"].default_value = max(0.05, outer_r * 0.18)
        radial_map.inputs["From Max"].default_value = min(0.94, outer_r)

        hollow_t = max(0.0, (t - 0.38) / 0.62)
        hollow_map.inputs["From Min"].default_value = 0.05
        hollow_map.inputs["From Max"].default_value = 0.12 + 0.52 * hollow_t
        hollow_map.inputs["To Min"].default_value = max(0.0, 1.0 - hollow_t * 1.15)
        hollow_map.inputs["To Max"].default_value = 1.0

        # Erosión progresiva y deriva volumétrica 4D.
        sub_erode.inputs[1].default_value = 0.24 + 0.44 * (t ** 1.25)
        fade = max(0.05, 1.0 - max(0.0, (t - 0.58) / 0.42) ** 1.35 * 0.92)
        mul_density.inputs[1].default_value = density_scale * (0.75 + 0.55 * math.sin(min(1.0, t) * math.pi * 0.85)) * fade

        mapping.inputs["Location"].default_value = (
            seed_offset * 0.25 + 0.32 * t,
            seed_offset * 0.17 + 0.55 * t,
            seed_offset * 0.31 - 0.48 * t,
        )
        mapping.inputs["Rotation"].default_value = (0.12 * t, -0.10 * t, 0.55 * t)

    return update_frame


# =============================================================================
# PATRÓN 2: `energy_vortex` — Remolino volumétrico 3D con núcleo brillante y volutas
# =============================================================================
def _build_energy_vortex_scene(
    scene: bpy.types.Scene,
    params: dict[str, Any],
    *,
    seed: int,
) -> Any:
    _setup_transparent_world(scene, strength=0.02)
    _setup_ortho_camera(scene, ortho_scale=2.35, distance=4.2)

    primary = _parse_color_rgb(params.get("primary_color"), (0.95, 0.08, 0.14))
    secondary = _parse_color_rgb(params.get("secondary_color"), (0.08, 0.02, 0.04))
    swirl_strength = float(params.get("swirl", 2.8))
    emission_gain = float(params.get("emission_strength", 9.0))

    _add_area_light("VortexRimLight", (2.2, 2.0, 2.4), (35.0, 35.0, 0.0), energy=90.0, color=primary, size=2.0)

    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))
    domain = bpy.context.active_object
    assert domain is not None
    domain.name = "EnergyVortexDomain"

    mat = bpy.data.materials.new("EnergyVortexMat")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    vol_node = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol_node.inputs["Color"].default_value = (secondary[0], secondary[1], secondary[2], 1.0)
    vol_node.inputs["Anisotropy"].default_value = 0.35

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")

    # Torsión espiral procedural usando coordenadas cilíndricas + Noise 4D.
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    atan_node = nt.nodes.new("ShaderNodeMath")
    atan_node.operation = "ARCTAN2"

    vec_len = nt.nodes.new("ShaderNodeVectorMath")
    vec_len.operation = "LENGTH"

    twist_mul = nt.nodes.new("ShaderNodeMath")
    twist_mul.operation = "MULTIPLY"
    twist_mul.inputs[1].default_value = swirl_strength * 1.15

    arm_phase = nt.nodes.new("ShaderNodeMath")
    arm_phase.operation = "ADD"

    arm_freq = nt.nodes.new("ShaderNodeMath")
    arm_freq.operation = "MULTIPLY"
    arm_freq.inputs[1].default_value = 3.0

    arm_sin = nt.nodes.new("ShaderNodeMath")
    arm_sin.operation = "SINE"

    arm_map = nt.nodes.new("ShaderNodeMapRange")
    arm_map.inputs["From Min"].default_value = -1.0
    arm_map.inputs["From Max"].default_value = 1.0
    arm_map.inputs["To Min"].default_value = 0.0
    arm_map.inputs["To Max"].default_value = 1.0

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "3D"
    noise.inputs["Scale"].default_value = 2.2
    noise.inputs["Detail"].default_value = 3.5
    noise.inputs["Roughness"].default_value = 0.55
    noise.inputs["Distortion"].default_value = 0.55

    outer_map = nt.nodes.new("ShaderNodeMapRange")
    outer_map.clamp = True
    outer_map.inputs["From Min"].default_value = 0.10
    outer_map.inputs["From Max"].default_value = 0.86
    outer_map.inputs["To Min"].default_value = 1.0
    outer_map.inputs["To Max"].default_value = 0.0

    core_map = nt.nodes.new("ShaderNodeMapRange")
    core_map.clamp = True
    core_map.inputs["From Min"].default_value = 0.0
    core_map.inputs["From Max"].default_value = 0.42
    core_map.inputs["To Min"].default_value = 1.0
    core_map.inputs["To Max"].default_value = 0.0

    wisp_mul = nt.nodes.new("ShaderNodeMath")
    wisp_mul.operation = "MULTIPLY"

    erode_sub = nt.nodes.new("ShaderNodeMath")
    erode_sub.operation = "SUBTRACT"
    erode_sub.use_clamp = True
    erode_sub.inputs[1].default_value = 0.18

    body_mul = nt.nodes.new("ShaderNodeMath")
    body_mul.operation = "MULTIPLY"

    dens_mul = nt.nodes.new("ShaderNodeMath")
    dens_mul.operation = "MULTIPLY"
    dens_mul.inputs[1].default_value = 11.0

    emit_combine = nt.nodes.new("ShaderNodeMath")
    emit_combine.operation = "MULTIPLY_ADD"
    emit_combine.inputs[1].default_value = 0.85

    emit_scale = nt.nodes.new("ShaderNodeMath")
    emit_scale.operation = "MULTIPLY"
    emit_scale.inputs[1].default_value = emission_gain

    emit_color_mix = nt.nodes.new("ShaderNodeMix")
    emit_color_mix.data_type = "RGBA"
    emit_color_mix.inputs[6].default_value = (secondary[0], secondary[1], secondary[2], 1.0)
    emit_color_mix.inputs[7].default_value = (primary[0], primary[1], primary[2], 1.0)

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], sep_xyz.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], vec_len.inputs[0])

    nt.links.new(sep_xyz.outputs["Y"], atan_node.inputs[0])
    nt.links.new(sep_xyz.outputs["X"], atan_node.inputs[1])
    nt.links.new(vec_len.outputs["Value"], twist_mul.inputs[0])
    nt.links.new(atan_node.outputs["Value"], arm_phase.inputs[0])
    nt.links.new(twist_mul.outputs["Value"], arm_phase.inputs[1])
    nt.links.new(arm_phase.outputs["Value"], arm_freq.inputs[0])
    nt.links.new(arm_freq.outputs["Value"], arm_sin.inputs[0])
    nt.links.new(arm_sin.outputs["Value"], arm_map.inputs["Value"])

    nt.links.new(vec_len.outputs["Value"], outer_map.inputs["Value"])
    nt.links.new(vec_len.outputs["Value"], core_map.inputs["Value"])

    nt.links.new(arm_map.outputs["Result"], wisp_mul.inputs[0])
    nt.links.new(noise.outputs["Fac"], wisp_mul.inputs[1])
    nt.links.new(wisp_mul.outputs["Value"], erode_sub.inputs[0])
    nt.links.new(erode_sub.outputs["Value"], body_mul.inputs[0])
    nt.links.new(outer_map.outputs["Result"], body_mul.inputs[1])
    nt.links.new(body_mul.outputs["Value"], dens_mul.inputs[0])

    nt.links.new(core_map.outputs["Result"], emit_combine.inputs[0])
    nt.links.new(body_mul.outputs["Value"], emit_combine.inputs[2])
    nt.links.new(emit_combine.outputs["Value"], emit_scale.inputs[0])
    nt.links.new(core_map.outputs["Result"], emit_color_mix.inputs[0])

    nt.links.new(dens_mul.outputs["Value"], vol_node.inputs["Density"])
    nt.links.new(emit_scale.outputs["Value"], vol_node.inputs["Emission Strength"])
    nt.links.new(emit_color_mix.outputs[2], vol_node.inputs["Emission Color"])
    nt.links.new(vol_node.outputs["Volume"], out_node.inputs["Volume"])

    if hasattr(mat, "cycles") and hasattr(mat.cycles, "volume_step_rate"):
        mat.cycles.volume_step_rate = 1.5 if scene.cycles.device == "GPU" else 3.5

    domain.data.materials.append(mat)
    seed_offset = float(seed % 113) * 0.29

    def update_frame(t: float) -> None:
        outer_r = 0.45 + 0.46 * (t ** 0.70)
        outer_map.inputs["From Max"].default_value = min(0.92, outer_r)
        core_map.inputs["From Max"].default_value = max(0.08, 0.46 * (1.0 - 0.65 * t))

        erode_sub.inputs[1].default_value = 0.14 + 0.46 * (t ** 1.30)
        fade = max(0.04, 1.0 - max(0.0, (t - 0.55) / 0.45) ** 1.25 * 0.94)
        dens_mul.inputs[1].default_value = 11.5 * fade
        emit_scale.inputs[1].default_value = emission_gain * (1.15 - 0.75 * t) * fade

        mapping.inputs["Location"].default_value = (seed_offset * 0.2, seed_offset * 0.3, -0.65 * t)
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, -t * math.pi * 2.2)

    return update_frame


# =============================================================================
# PATRÓN 3: `ground_fissure_pbr` — Grietas 3D esculpidas con luz cenital y núcleo emisivo
# =============================================================================
def _build_fissure_segments(rng: random.Random, branch_count: int) -> list[tuple[float, float, float, float, float, float, float]]:
    segments: list[tuple[float, float, float, float, float, float, float]] = []
    max_r = 0.84

    def grow(x: float, y: float, ang: float, steps: int, step_len: float, dist: float, w_scale: float, depth: int) -> None:
        cx, cy, cur_a, cur_d = x, y, ang, dist
        for step in range(steps):
            cur_a += rng.uniform(-0.42, 0.42)
            sl = step_len * rng.uniform(0.8, 1.25)
            nx = cx + math.cos(cur_a) * sl
            ny = cy + math.sin(cur_a) * sl
            rad = math.hypot(nx, ny)
            if rad > max_r:
                scale = max_r / rad
                nx *= scale
                ny *= scale
                sl = math.hypot(nx - cx, ny - cy)
                if sl < 1e-4:
                    break
            nd = cur_d + sl
            taper = w_scale * max(0.32, 1.0 - 0.55 * (step / max(1, steps)))
            segments.append((cx, cy, nx, ny, cur_d, nd, taper))
            if depth < 2 and 1 <= step <= steps - 2 and rng.random() < (0.8 if depth == 0 else 0.45):
                side = -1.0 if rng.random() < 0.5 else 1.0
                grow(
                    nx,
                    ny,
                    cur_a + side * rng.uniform(0.45, 0.95),
                    max(2, steps - step - 1),
                    step_len * 0.78,
                    nd,
                    taper * 0.68,
                    depth + 1,
                )
            cx, cy, cur_d = nx, ny, nd

    for idx in range(branch_count):
        ang = (2.0 * math.pi * idx / branch_count) + rng.uniform(-0.25, 0.25)
        grow(0.0, 0.0, ang, steps=6, step_len=0.14, dist=0.0, w_scale=1.0, depth=0)

    max_path = max((s[5] for s in segments), default=1.0)
    inv = 1.0 / max(max_path, 1e-5)
    return [(x0, y0, x1, y1, d0 * inv, d1 * inv, ws) for (x0, y0, x1, y1, d0, d1, ws) in segments]


def _build_ground_fissure_pbr_scene(
    scene: bpy.types.Scene,
    params: dict[str, Any],
    *,
    seed: int,
) -> Any:
    _setup_transparent_world(scene, strength=0.05)
    _setup_ortho_camera(scene, ortho_scale=2.05, distance=3.5)

    primary = _parse_color_rgb(params.get("primary_color"), (0.04, 0.04, 0.05))
    accent = _parse_color_rgb(params.get("accent_color", params.get("secondary_color")), (0.85, 0.04, 0.10))
    branch_count = max(3, int(params.get("branch_count", 8)))
    crack_width = float(params.get("crack_width", 0.055))
    glow_strength = float(params.get("glow_intensity", 2.4))

    # Iluminación cenital rasante para resaltar los bordes astillados y la profundidad de las grietas.
    _add_area_light("FissureKey", (1.6, 1.2, 2.4), (32.0, 26.0, 0.0), energy=140.0, color=(0.85, 0.90, 1.0), size=1.4)
    _add_area_light("FissureFill", (-1.8, -1.4, 1.8), (-28.0, -32.0, 0.0), energy=45.0, color=(0.45, 0.48, 0.58), size=2.2)

    # Malla de plano de alta densidad para esculpir fisuras reales en Z por cuadro.
    grid_res = 96
    mesh = bpy.data.meshes.new("FissurePlane")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=grid_res, y_segments=grid_res, size=1.0)
    bm.to_mesh(mesh)
    bm.free()

    # Capas de atributo por vértice para máscara de visibilidad, borde y núcleo emisivo.
    mask_attr = mesh.color_attributes.new(name="FissureMask", type="FLOAT_COLOR", domain="POINT")
    glow_attr = mesh.color_attributes.new(name="FissureGlow", type="FLOAT_COLOR", domain="POINT")

    plane_obj = bpy.data.objects.new("GroundFissureObj", mesh)
    bpy.context.collection.objects.link(plane_obj)

    mat = bpy.data.materials.new("GroundFissurePBRMat")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (primary[0], primary[1], primary[2], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    bsdf.inputs["Emission Color"].default_value = (accent[0], accent[1], accent[2], 1.0)

    attr_mask = nt.nodes.new("ShaderNodeAttribute")
    attr_mask.attribute_name = "FissureMask"
    attr_glow = nt.nodes.new("ShaderNodeAttribute")
    attr_glow.attribute_name = "FissureGlow"

    # Detalle micro-rocoso en el labio de la grieta.
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35

    glow_mul = nt.nodes.new("ShaderNodeMath")
    glow_mul.operation = "MULTIPLY"
    glow_mul.inputs[1].default_value = glow_strength

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(attr_glow.outputs["Fac"], glow_mul.inputs[0])
    nt.links.new(glow_mul.outputs["Value"], bsdf.inputs["Emission Strength"])
    nt.links.new(attr_mask.outputs["Fac"], mix_shader.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_shader.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs["Shader"], out_node.inputs["Surface"])

    plane_obj.data.materials.append(mat)

    rng = random.Random(seed)
    segments = _build_fissure_segments(rng, branch_count)
    n_verts = len(mesh.vertices)
    base_xy = np.array([(v.co.x, v.co.y) for v in mesh.vertices], dtype=np.float32)
    px = base_xy[:, 0]
    py = base_xy[:, 1]
    # Pequeña rugosidad determinista en la roca circundante.
    np_rng = np.random.default_rng(seed)
    rock_jitter = np_rng.uniform(-0.012, 0.012, size=n_verts).astype(np.float32)

    def update_frame(t: float) -> None:
        front = min(1.0, 0.22 + 0.85 * (min(1.0, t / 0.56) ** 0.85))
        climax = math.exp(-((t - 0.55) / 0.30) ** 2)
        width_mult = 0.65 + 0.85 * climax - 0.20 * max(0.0, (t - 0.70) / 0.30)
        fade = max(0.06, 1.0 - max(0.0, (t - 0.65) / 0.35) ** 1.25 * 0.90)

        min_norm_d = np.full(n_verts, 10.0, dtype=np.float32)
        for x0, y0, x1, y1, b_t, tip_t, ws in segments:
            if b_t >= front:
                continue
            prog = 1.0 if tip_t <= front else (front - b_t) / max(1e-5, tip_t - b_t)
            ex = x0 + (x1 - x0) * prog
            ey = y0 + (y1 - y0) * prog
            abx = np.float32(ex - x0)
            aby = np.float32(ey - y0)
            ab_sq = float(abx * abx + aby * aby)
            if ab_sq < 1e-10:
                continue
            apx = px - np.float32(x0)
            apy = py - np.float32(y0)
            proj = np.clip((apx * abx + apy * aby) / np.float32(ab_sq), 0.0, 1.0)
            dist = np.hypot(apx - proj * abx, apy - proj * aby)
            local_w = np.float32(crack_width * ws * width_mult) * (1.0 - 0.35 * proj)
            norm_d = dist / np.maximum(local_w, np.float32(1e-4))
            min_norm_d = np.minimum(min_norm_d, norm_d)

        # Desplazamiento Z físico: cavidad profunda en el centro de la grieta + labio levantado alrededor.
        trench = np.clip(1.0 - min_norm_d, 0.0, 1.0) ** 1.4
        rim = np.exp(-np.square((min_norm_d - 1.25) / 0.45)) * 0.065
        z_coords = -0.26 * trench + rim + rock_jitter * np.clip(2.4 - min_norm_d, 0.0, 1.0)

        # Visibilidad suave en el contorno del labio rocoso + brillo emisivo fino concentrado en el fondo.
        vis = np.clip((2.55 - min_norm_d) / 1.15, 0.0, 1.0) * np.float32(fade)
        glow = (np.clip(1.0 - min_norm_d * 1.55, 0.0, 1.0) ** 2.2) * np.float32((0.35 + 0.85 * climax) * fade)

        coords = np.empty((n_verts, 3), dtype=np.float32)
        coords[:, 0] = px
        coords[:, 1] = py
        coords[:, 2] = z_coords
        mesh.vertices.foreach_set("co", coords.ravel())

        mask_rgba = np.ones((n_verts, 4), dtype=np.float32)
        mask_rgba[:, 0] = vis
        mask_rgba[:, 1] = vis
        mask_rgba[:, 2] = vis
        mask_attr.data.foreach_set("color", mask_rgba.ravel())

        glow_rgba = np.ones((n_verts, 4), dtype=np.float32)
        glow_rgba[:, 0] = glow
        glow_rgba[:, 1] = glow
        glow_rgba[:, 2] = glow
        glow_attr.data.foreach_set("color", glow_rgba.ravel())

        mesh.update()
        glow_mul.inputs[1].default_value = glow_strength * (0.4 + 0.8 * climax)

    return update_frame


PATTERN_BUILDERS = {
    "abyss_smoke": _build_abyss_smoke_scene,
    "energy_vortex": _build_energy_vortex_scene,
    "ground_fissure_pbr": _build_ground_fissure_pbr_scene,
}


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = Path(config["output_path"])
    params = config.get("params", {})
    pattern = str(config.get("pattern") or params.get("pattern") or "")

    if pattern not in PATTERN_BUILDERS:
        valid = ", ".join(sorted(PATTERN_BUILDERS))
        raise ValueError(f"Patrón volumétrico inválido: {pattern!r}. Soportados: {valid}.")

    grid = int(params.get("grid", 4))
    size = int(params.get("size", 1024))
    samples = int(params.get("samples", 24))
    seed = int(params.get("seed", 42))
    color_mode = str(params.get("color_mode", "colored"))
    cell_size = size // grid
    total_frames = grid * grid

    roblox_optimizer.clear_scene()
    scene = bpy.context.scene
    used_gpu = configure_cycles_gpu(scene, samples=samples, cell_size=cell_size)
    print(f"[volumetric_flipbook] pattern={pattern} grid={grid}x{grid} size={size} samples={samples} gpu={used_gpu}")

    update_frame = PATTERN_BUILDERS[pattern](scene, params, seed=seed)
    border_mask = _cell_border_mask(cell_size)
    sheet = np.zeros((size, size, 4), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="vfxcli_cells_") as tmp_dir:
        tmp = Path(tmp_dir)
        for idx in range(total_frames):
            t = idx / float(max(1, total_frames - 1))
            update_frame(t)
            cell_file = tmp / f"cell_{idx:03d}.png"
            scene.render.filepath = str(cell_file)
            bpy.ops.render.render(write_still=True)

            cell_rgba = _read_rendered_cell(cell_file, cell_size)
            cell_rgba = _apply_color_mode_post(cell_rgba, color_mode, border_mask)

            row = idx // grid
            col = idx % grid
            y0 = row * cell_size
            x0 = col * cell_size
            sheet[y0 : y0 + cell_size, x0 : x0 + cell_size] = cell_rgba

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_sheet_rgba(sheet, output_path)
    print(f"[volumetric_flipbook] Guardado flipbook RGBA en {output_path}")


if __name__ == "__main__":
    main()
