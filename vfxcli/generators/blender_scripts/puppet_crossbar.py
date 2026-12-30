"""Generador hard-surface Blender 4.2+ para cruceta monumental de marionetista (.glb).

Construye una cruceta victoriana imponente de madera carbonizada mate + abrazaderas,
remaches y anillos de hierro oscuro cepillado desde donde descienden los hilos de marioneta
(`Beam`), horneada en un atlas PBR 1024x1024 limpio sin brillo húmedo ni ruido Voronoi:
- Vigas principales: madera vieja carbonizada mate (`Roughness ~0.82`, veta direccional en Normal Map, `Metallic = 0.0`).
- Abrazadera central, casquillos extremos, remaches y 8 anillos de cuelgue: hierro oscuro cepillado
  (`Metallic = 0.85`, `Roughness = 0.45`).

Parámetros soportados en `params`:
- `target_size_studs` (float, defecto `34.0`): envergadura máxima exacta en studs.
- `texture_size` (int, defecto `1024`): resolución del atlas PBR horneado.
- `max_triangles` (int, defecto `4800`): límite máximo de triángulos (< 5,000 tris).
- `pivot` (str, defecto `"center"`): pivote centrado para rotación lenta suspendida en el aire.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import roblox_optimizer  # noqa: E402


def _srgb_hex(hex_str: str) -> tuple[float, float, float, float]:
    h = hex_str.strip().lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    to_lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (to_lin(r), to_lin(g), to_lin(b), 1.0)


def _create_charred_wood_material() -> bpy.types.Material:
    """Madera vieja carbonizada totalmente mate (~0.84) con veta longitudinal real en Normal Map."""
    mat = bpy.data.materials.new("Mat_CharredVictorianWood")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Estira las coordenadas para generar fibras alargadas de madera real (sin grano de granito).
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.6, 0.35, 1.6)

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = 3.2
    wave.inputs["Distortion"].default_value = 6.5
    wave.inputs["Detail"].default_value = 4.0
    wave.inputs["Detail Scale"].default_value = 1.8

    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 18.0
    fine.inputs["Detail"].default_value = 5.0
    fine.inputs["Roughness"].default_value = 0.60

    grain_mix = nt.nodes.new("ShaderNodeMath")
    grain_mix.operation = "MULTIPLY_ADD"
    grain_mix.inputs[1].default_value = 0.72

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 1.8

    # Paleta de madera quemada/envejecida mate (marrón carbón oscuro -> ceniza seca en vetas).
    wood_col = nt.nodes.new("ShaderNodeMix")
    wood_col.data_type = "RGBA"
    wood_col.inputs[6].default_value = _srgb_hex("#0D0A09")  # hendidura carbonizada
    wood_col.inputs[7].default_value = _srgb_hex("#241C17")  # fibra seca envejecida

    ao_col = nt.nodes.new("ShaderNodeMix")
    ao_col.data_type = "RGBA"
    ao_col.inputs[6].default_value = _srgb_hex("#070606")

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.15
    rough_map.inputs["From Max"].default_value = 0.85
    rough_map.inputs["To Min"].default_value = 0.78
    rough_map.inputs["To Max"].default_value = 0.90  # ~0.82-0.86 totalmente mate

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.04

    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], fine.inputs["Vector"])

    nt.links.new(wave.outputs["Fac"], grain_mix.inputs[0])
    nt.links.new(fine.outputs["Fac"], grain_mix.inputs[2])

    nt.links.new(grain_mix.outputs["Value"], wood_col.inputs[0])
    nt.links.new(ao.outputs["AO"], ao_col.inputs[0])
    nt.links.new(wood_col.outputs[2], ao_col.inputs[7])
    nt.links.new(ao_col.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(grain_mix.outputs["Value"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    nt.links.new(grain_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_forged_iron_material() -> bpy.types.Material:
    """Hierro forjado oscuro mate/cepillado para abrazaderas, remaches y anillos de cuelgue."""
    mat = bpy.data.materials.new("Mat_ForgedDarkIron")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.85

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 14.0
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.55

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = _srgb_hex("#191C22")
    col_mix.inputs[7].default_value = _srgb_hex("#303540")

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.40
    rough_map.inputs["To Max"].default_value = 0.52  # ~0.45 hierro cepillado

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.11
    bump.inputs["Distance"].default_value = 0.015

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], col_mix.inputs[0])
    nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_beveled_beam(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    material: bpy.types.Material,
    *,
    bevel_width: float = 0.10,
    bevel_segments: int = 1,
    taper_axis: str | None = None,
    taper_ratio: float = 0.82,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)

    if taper_axis in ("X", "Y"):
        half_len = (size[0] if taper_axis == "X" else size[1]) * 0.5
        for v in bm.verts:
            coord = abs(v.co.x if taper_axis == "X" else v.co.y)
            if half_len > 1e-6 and coord > half_len * 0.5:
                if taper_axis == "X":
                    v.co.y *= taper_ratio
                    v.co.z *= taper_ratio
                else:
                    v.co.x *= taper_ratio
                    v.co.z *= taper_ratio

    if bevel_width > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel_width,
            segments=bevel_segments,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )

    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.data.materials.append(material)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_bolt_rivet(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    material: bpy.types.Material,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=6,
        radius1=radius,
        radius2=radius * 0.88,
        depth=height,
    )
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.rotation_euler = rotation_euler
    obj.data.materials.append(material)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_iron_ring(
    name: str,
    center: tuple[float, float, float],
    major_radius: float,
    minor_radius: float,
    material: bpy.types.Material,
    rotation_euler: tuple[float, float, float] = (math.pi * 0.5, 0.0, 0.0),
) -> bpy.types.Object:
    """Crea un anillo de hierro forjado (toro low-poly limpio) para anclar hilos de marioneta."""
    bpy.ops.mesh.primitive_torus_add(
        align="WORLD",
        location=center,
        rotation=rotation_euler,
        major_segments=14,
        minor_segments=6,
        major_radius=major_radius,
        minor_radius=minor_radius,
    )
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return obj


def _add_end_collar_and_ring(
    prefix: str,
    pos: tuple[float, float, float],
    collar_size: tuple[float, float, float],
    ring_rot: tuple[float, float, float],
    iron_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    objs: list[bpy.types.Object] = []
    # Casquillo / abrazadera metálica en el extremo de la viga
    objs.append(
        _add_beveled_beam(
            f"{prefix}_Collar",
            collar_size,
            pos,
            iron_mat,
            bevel_width=0.05,
            bevel_segments=1,
        )
    )
    # Remaches superior e inferior
    objs.append(
        _add_bolt_rivet(
            f"{prefix}_RivTop",
            (pos[0], pos[1], pos[2] + collar_size[2] * 0.52),
            0.16,
            0.12,
            iron_mat,
        )
    )
    # Ojal + anillo colgante inferior para los hilos del cuerpo espiritual
    eyebolt_z = pos[2] - collar_size[2] * 0.5 - 0.20
    objs.append(
        _add_bolt_rivet(
            f"{prefix}_Stem",
            (pos[0], pos[1], eyebolt_z + 0.12),
            0.14,
            0.34,
            iron_mat,
        )
    )
    objs.append(
        _add_iron_ring(
            f"{prefix}_Ring",
            (pos[0], pos[1], eyebolt_z - 0.42),
            major_radius=0.52,
            minor_radius=0.12,
            material=iron_mat,
            rotation_euler=ring_rot,
        )
    )
    return objs


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = config["output_path"]
    params = config.get("params", {})

    target_size = float(params.get("target_size_studs", 34.0))
    max_triangles = int(params.get("max_triangles", 4800))
    pivot = str(params.get("pivot", "center"))
    texture_size = int(params.get("texture_size", 1024))

    roblox_optimizer.clear_scene()

    wood_mat = _create_charred_wood_material()
    iron_mat = _create_forged_iron_material()

    parts: list[bpy.types.Object] = []

    # 1) Espina longitudinal principal (34.0 studs a lo largo de Y)
    spine_len = 34.0
    parts.append(
        _add_beveled_beam(
            "MainSpine",
            (1.75, spine_len, 1.45),
            (0.0, 0.0, 0.0),
            wood_mat,
            bevel_width=0.12,
            bevel_segments=1,
            taper_axis="Y",
            taper_ratio=0.84,
        )
    )

    # 2) Travesaño principal de hombros/manos (27.0 studs a lo largo de X, y = -3.4)
    main_cross_y = -3.4
    main_cross_len = 27.0
    parts.append(
        _add_beveled_beam(
            "MainCrossbar",
            (main_cross_len, 1.65, 1.38),
            (0.0, main_cross_y, -0.05),
            wood_mat,
            bevel_width=0.11,
            bevel_segments=1,
            taper_axis="X",
            taper_ratio=0.82,
        )
    )

    # 3) Travesaño secundario frontal para cabeza/hilos superiores (18.5 studs en X, y = +8.2, ligeramente elevado)
    head_cross_y = 8.2
    head_cross_len = 18.5
    parts.append(
        _add_beveled_beam(
            "HeadCrossbar",
            (head_cross_len, 1.35, 1.15),
            (0.0, head_cross_y, 0.65),
            wood_mat,
            bevel_width=0.10,
            bevel_segments=1,
            taper_axis="X",
            taper_ratio=0.84,
        )
    )

    # 4) Poste vertical superior (empuñadura monumental del marionetista) + anillo superior
    parts.append(
        _add_beveled_beam(
            "KingpinPost",
            (1.45, 1.45, 4.8),
            (0.0, main_cross_y, 2.55),
            wood_mat,
            bevel_width=0.10,
            bevel_segments=1,
        )
    )
    parts.append(
        _add_beveled_beam(
            "KingpinCap",
            (1.75, 1.75, 0.65),
            (0.0, main_cross_y, 4.95),
            iron_mat,
            bevel_width=0.06,
            bevel_segments=1,
        )
    )
    parts.append(
        _add_iron_ring(
            "KingpinTopRing",
            (0.0, main_cross_y, 5.85),
            major_radius=0.72,
            minor_radius=0.15,
            material=iron_mat,
            rotation_euler=(math.pi * 0.5, 0.0, 0.0),
        )
    )

    # 5) Abrazadera central pesada de hierro en la intersección principal + 8 remaches
    parts.append(
        _add_beveled_beam(
            "CenterClampX",
            (4.8, 2.05, 1.78),
            (0.0, main_cross_y, 0.0),
            iron_mat,
            bevel_width=0.06,
            bevel_segments=1,
        )
    )
    parts.append(
        _add_beveled_beam(
            "CenterClampY",
            (2.15, 4.8, 1.78),
            (0.0, main_cross_y, 0.0),
            iron_mat,
            bevel_width=0.06,
            bevel_segments=1,
        )
    )
    for dx, dy in ((-1.9, 0.0), (1.9, 0.0), (0.0, -1.9), (0.0, 1.9)):
        for sz in (-1.0, 1.0):
            parts.append(
                _add_bolt_rivet(
                    f"CenterBolt_{dx}_{dy}_{sz}",
                    (dx, main_cross_y + dy, sz * 0.94),
                    0.20,
                    0.16,
                    iron_mat,
                )
            )

    # 6) Abrazadera secundaria en la unión del travesaño de cabeza
    parts.append(
        _add_beveled_beam(
            "HeadClamp",
            (2.4, 2.4, 2.35),
            (0.0, head_cross_y, 0.35),
            iron_mat,
            bevel_width=0.06,
            bevel_segments=1,
        )
    )
    for sx in (-0.8, 0.8):
        parts.append(
            _add_bolt_rivet(
                f"HeadBolt_{sx}",
                (sx, head_cross_y, 1.58),
                0.18,
                0.15,
                iron_mat,
            )
        )

    # 7) Casquillos de hierro y anillos de cuelgue en los 6 extremos + 2 puntos intermedios (8 anillos)
    # Extremos del travesaño principal (X = +-12.6)
    for sx in (-1.0, 1.0):
        parts.extend(
            _add_end_collar_and_ring(
                f"MainTip_{sx}",
                (sx * (main_cross_len * 0.5 - 0.9), main_cross_y, -0.05),
                (1.65, 1.65, 1.45),
                (math.pi * 0.5, 0.0, math.pi * 0.5),
                iron_mat,
            )
        )
    # Extremos del travesaño de cabeza (X = +-8.4)
    for sx in (-1.0, 1.0):
        parts.extend(
            _add_end_collar_and_ring(
                f"HeadTip_{sx}",
                (sx * (head_cross_len * 0.5 - 0.8), head_cross_y, 0.65),
                (1.45, 1.42, 1.25),
                (math.pi * 0.5, 0.0, math.pi * 0.5),
                iron_mat,
            )
        )
    # Extremos de la espina longitudinal (Y = +-16.0)
    for sy in (-1.0, 1.0):
        parts.extend(
            _add_end_collar_and_ring(
                f"SpineTip_{sy}",
                (0.0, sy * (spine_len * 0.5 - 1.0), 0.0),
                (1.75, 1.70, 1.50),
                (math.pi * 0.5, 0.0, 0.0),
                iron_mat,
            )
        )
    # Dos anillos intermedios en los brazos principales para densidad de red de hilos
    for sx in (-1.0, 1.0):
        parts.extend(
            _add_end_collar_and_ring(
                f"MidArm_{sx}",
                (sx * 6.5, main_cross_y, -0.05),
                (1.25, 1.85, 1.60),
                (math.pi * 0.5, 0.0, 0.0),
                iron_mat,
            )
        )

    mesh_obj = roblox_optimizer.join_objects(parts, name="PuppetCrossbar")
    roblox_optimizer.scale_to_target_size(mesh_obj, target_size)
    roblox_optimizer.set_pivot(mesh_obj, pivot=pivot)
    roblox_optimizer.decimate_if_needed(mesh_obj, max_triangles=max_triangles)
    roblox_optimizer.recalculate_normals_outward(mesh_obj)
    roblox_optimizer.bake_multimaterial_pbr(
        mesh_obj,
        texture_size=texture_size,
        material_name="RobloxPBR_PuppetCrossbar",
    )
    roblox_optimizer.export_glb(mesh_obj, output_path)


if __name__ == "__main__":
    main()
