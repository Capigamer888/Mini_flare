"""Generador hard-surface Blender 4.2+ para maletín ocultista victoriano con tapa articulada real (.glb).

Construye geometría limpia con bordes biselados (`Bevel`) y materiales PBR estrictamente separados
(sin ruido Voronoi uniforme), horneados en un atlas PBR 1024x1024 (`BaseColor` + `MetallicRoughness` + `Normal`):
- Cuerpo rectangular: cuero negro-café oscuro totalmente mate (`Roughness ~0.78`, micro-grano fino).
- Esquineros reforzados, marco perimetral, bisagras y correas: hierro oscuro cepillado (`Metallic = 0.85`, `Roughness = 0.45`).
- Cierres frontales, asa rígida superior y emblema ocultista fino: latón envejecido mate (`#8F7438`, `Metallic = 0.88`, `Roughness = 0.42`).

Parámetros soportados en `params`:
- `part` (str, defecto `"base"`): `"base"` (cuerpo hueco inferior, `pivot="bottom"`) o `"lid"` (tapa rígida superior
  con pivote exacto en el eje trasero de la bisagra para rotar `0° -> 65°` en Luau).
- `target_size_studs` (float, defecto `3.4`): ancho externo exacto en studs (idéntico en base y tapa para calce perfecto).
- `texture_size` (int, defecto `1024`): resolución del atlas PBR horneado.
- `max_triangles` (int, defecto `6000`): límite máximo de triángulos para Roblox.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import roblox_optimizer  # noqa: E402


# ---------------------------------------------------------------------------
# Materiales PBR hard-surface separados (cero Voronoi uniforme)
# ---------------------------------------------------------------------------


def _srgb_hex(hex_str: str) -> tuple[float, float, float, float]:
    h = hex_str.strip().lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    to_lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (to_lin(r), to_lin(g), to_lin(b), 1.0)


def _create_matte_leather_material() -> bpy.types.Material:
    """Cuero negro-café oscuro totalmente mate con micro-grano fino en Normal Map."""
    mat = bpy.data.materials.new("Mat_VictorianLeather")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0

    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Micro-grano fino de cuero curtido (sin manchas ni aspecto esponjoso).
    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 62.0
    grain.inputs["Detail"].default_value = 5.0
    grain.inputs["Roughness"].default_value = 0.55

    # Variación orgánica sutil de envejecimiento mate del cuero.
    wear = nt.nodes.new("ShaderNodeTexNoise")
    wear.inputs["Scale"].default_value = 4.5
    wear.inputs["Detail"].default_value = 3.0
    wear.inputs["Roughness"].default_value = 0.50

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = _srgb_hex("#120E0C")  # cuero negro-café profundo
    col_mix.inputs[7].default_value = _srgb_hex("#221915")  # desgaste sutil cálido mate

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.2
    rough_map.inputs["From Max"].default_value = 0.8
    rough_map.inputs["To Min"].default_value = 0.74
    rough_map.inputs["To Max"].default_value = 0.84  # ~0.78 totalmente mate

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.008

    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], wear.inputs["Vector"])
    nt.links.new(wear.outputs["Fac"], col_mix.inputs[0])
    nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(wear.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_interior_lining_material() -> bpy.types.Material:
    """Interior oscuro mate aterciopelado para la cavidad hueca del maletín."""
    mat = bpy.data.materials.new("Mat_DarkVelvetInterior")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = _srgb_hex("#0A080B")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.94
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_brushed_iron_material() -> bpy.types.Material:
    """Hierro oscuro cepillado para esquineros, marcos, bisagras y correas."""
    mat = bpy.data.materials.new("Mat_BrushedDarkIron")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.85

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (18.0, 2.5, 18.0)

    brush = nt.nodes.new("ShaderNodeTexNoise")
    brush.inputs["Scale"].default_value = 14.0
    brush.inputs["Detail"].default_value = 5.0
    brush.inputs["Roughness"].default_value = 0.55

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = _srgb_hex("#1B1D22")
    col_mix.inputs[7].default_value = _srgb_hex("#2D313A")

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.40
    rough_map.inputs["To Max"].default_value = 0.50  # ~0.45 cepillado

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.09
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], brush.inputs["Vector"])
    nt.links.new(brush.outputs["Fac"], col_mix.inputs[0])
    nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(brush.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(brush.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_aged_brass_material() -> bpy.types.Material:
    """Latón envejecido mate (#8F7438) para cierres frontales, asa y emblema ocultista."""
    mat = bpy.data.materials.new("Mat_AgedVictorianBrass")
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.88

    tc = nt.nodes.new("ShaderNodeTexCoord")
    patina = nt.nodes.new("ShaderNodeTexNoise")
    patina.inputs["Scale"].default_value = 12.0
    patina.inputs["Detail"].default_value = 4.0
    patina.inputs["Roughness"].default_value = 0.52

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = _srgb_hex("#6E5728")  # pátina oscura sutil
    col_mix.inputs[7].default_value = _srgb_hex("#8F7438")  # latón envejecido mate exacto

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.37
    rough_map.inputs["To Max"].default_value = 0.47  # ~0.42 satinado envejecido

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], patina.inputs["Vector"])
    nt.links.new(patina.outputs["Fac"], col_mix.inputs[0])
    nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(patina.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(patina.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Primitivas hard-surface con biseles afilados (`Bevel`)
# ---------------------------------------------------------------------------


def _add_beveled_box(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    material: bpy.types.Material,
    *,
    bevel_width: float = 0.018,
    bevel_segments: int = 2,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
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
    obj.rotation_euler = rotation_euler
    obj.data.materials.append(material)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_cylinder(
    name: str,
    radius: float,
    depth: float,
    center: tuple[float, float, float],
    material: bpy.types.Material,
    *,
    segments: int = 12,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.rotation_euler = rotation_euler
    obj.data.materials.append(material)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_hollow_shell(
    name: str,
    width: float,
    depth: float,
    height: float,
    wall: float,
    z_bottom: float,
    open_side: str,
    outer_mat: bpy.types.Material,
    inner_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Construye una caja hueca hard-surface (5 paredes limpias) con interior forrado oscuro."""
    parts: list[bpy.types.Object] = []
    # Panel cerrado (fondo en 'base' o techo en 'lid').
    plate_z = z_bottom + wall * 0.5 if open_side == "top" else z_bottom + height - wall * 0.5
    parts.append(
        _add_beveled_box(
            f"{name}_Plate",
            (width, depth, wall),
            (0.0, 0.0, plate_z),
            outer_mat,
            bevel_width=0.022,
        )
    )

    wall_h = height - wall
    wall_z = z_bottom + wall + wall_h * 0.5 if open_side == "top" else z_bottom + wall_h * 0.5

    # Paredes frontal (-Y) y trasera (+Y)
    for tag, y_pos in (("Front", -depth * 0.5 + wall * 0.5), ("Back", depth * 0.5 - wall * 0.5)):
        parts.append(
            _add_beveled_box(
                f"{name}_{tag}Wall",
                (width, wall, wall_h + 0.01),
                (0.0, y_pos, wall_z),
                outer_mat,
                bevel_width=0.018,
            )
        )

    # Paredes izquierda (-X) y derecha (+X)
    inner_d = depth - 2.0 * wall + 0.01
    for tag, x_pos in (("Left", -width * 0.5 + wall * 0.5), ("Right", width * 0.5 - wall * 0.5)):
        parts.append(
            _add_beveled_box(
                f"{name}_{tag}Wall",
                (wall, inner_d, wall_h + 0.01),
                (x_pos, 0.0, wall_z),
                outer_mat,
                bevel_width=0.018,
            )
        )

    # Forro oscuro interior en el fondo/techo para lectura nítida al abrir.
    liner_z = z_bottom + wall + 0.012 if open_side == "top" else z_bottom + height - wall - 0.012
    parts.append(
        _add_beveled_box(
            f"{name}_Liner",
            (width - 2.0 * wall - 0.01, depth - 2.0 * wall - 0.01, 0.02),
            (0.0, 0.0, liner_z),
            inner_mat,
            bevel_width=0.0,
        )
    )
    return parts


def _add_corner_guards(
    prefix: str,
    width: float,
    depth: float,
    z_corner: float,
    is_top: bool,
    iron_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Esquineros reforzados en L de hierro cepillado + remaches con ancho externo exacto."""
    objs: list[bpy.types.Object] = []
    arm = 0.28
    thick = 0.032
    vert_h = 0.26
    z_dir = -1.0 if is_top else 1.0
    z_mid_v = z_corner + z_dir * (vert_h * 0.5)
    z_cap = z_corner + (-thick * 0.3 if is_top else thick * 0.3)

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx = sx * (width * 0.5 + thick * 0.35)
            cy = sy * (depth * 0.5 + thick * 0.35)
            # Placa sobre cara X
            objs.append(
                _add_beveled_box(
                    f"{prefix}_CX_{sx}_{sy}",
                    (thick, arm, vert_h),
                    (cx, sy * (depth * 0.5 - arm * 0.5 + thick * 0.5), z_mid_v),
                    iron_mat,
                    bevel_width=0.006,
                    bevel_segments=1,
                )
            )
            # Placa sobre cara Y
            objs.append(
                _add_beveled_box(
                    f"{prefix}_CY_{sx}_{sy}",
                    (arm, thick, vert_h),
                    (sx * (width * 0.5 - arm * 0.5 + thick * 0.5), cy, z_mid_v),
                    iron_mat,
                    bevel_width=0.006,
                    bevel_segments=1,
                )
            )
            # Tapa horizontal del esquinero
            objs.append(
                _add_beveled_box(
                    f"{prefix}_CZ_{sx}_{sy}",
                    (arm + thick * 0.4, arm + thick * 0.4, thick),
                    (
                        sx * (width * 0.5 - arm * 0.5 + thick * 0.35),
                        sy * (depth * 0.5 - arm * 0.5 + thick * 0.35),
                        z_cap,
                    ),
                    iron_mat,
                    bevel_width=0.006,
                    bevel_segments=1,
                )
            )
            # Remaches discretos en caras laterales
            objs.append(
                _add_cylinder(
                    f"{prefix}_RivY_{sx}_{sy}",
                    0.022,
                    0.022,
                    (sx * (width * 0.5 - arm * 0.65), cy + sy * 0.014, z_corner + z_dir * 0.14),
                    iron_mat,
                    segments=8,
                    rotation_euler=(math.pi * 0.5, 0.0, 0.0),
                )
            )
            objs.append(
                _add_cylinder(
                    f"{prefix}_RivX_{sx}_{sy}",
                    0.022,
                    0.022,
                    (cx + sx * 0.014, sy * (depth * 0.5 - arm * 0.65), z_corner + z_dir * 0.14),
                    iron_mat,
                    segments=8,
                    rotation_euler=(0.0, math.pi * 0.5, 0.0),
                )
            )
    return objs


def _add_perimeter_frame(
    prefix: str,
    width: float,
    depth: float,
    z_center: float,
    rail_h: float,
    iron_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Marco perimetral afilado de hierro oscuro alrededor de la boca/borde del maletín."""
    t = 0.036
    objs: list[bpy.types.Object] = []
    for tag, y_pos in (("F", -depth * 0.5 - t * 0.25), ("B", depth * 0.5 + t * 0.25)):
        objs.append(
            _add_beveled_box(
                f"{prefix}_Rail{tag}",
                (width + t * 1.4, t, rail_h),
                (0.0, y_pos, z_center),
                iron_mat,
                bevel_width=0.005,
                bevel_segments=1,
            )
        )
    for tag, x_pos in (("L", -width * 0.5 - t * 0.25), ("R", width * 0.5 + t * 0.25)):
        objs.append(
            _add_beveled_box(
                f"{prefix}_Rail{tag}",
                (t, depth + t * 1.4, rail_h),
                (x_pos, 0.0, z_center),
                iron_mat,
                bevel_width=0.005,
                bevel_segments=1,
            )
        )
    return objs


def _build_briefcase_base(
    width: float,
    depth: float,
    base_h: float,
    leather_mat: bpy.types.Material,
    interior_mat: bpy.types.Material,
    iron_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    objs: list[bpy.types.Object] = []
    wall = 0.11

    # 1) Cuerpo hueco rectangular de cuero oscuro mate
    objs.extend(_add_hollow_shell("BaseShell", width, depth, base_h, wall, 0.03, "top", leather_mat, interior_mat))

    # 2) Marco perimetral superior (boca de cierre) e inferior en hierro cepillado
    objs.extend(_add_perimeter_frame("BaseTopRim", width, depth, base_h + 0.01, 0.055, iron_mat))
    objs.extend(_add_perimeter_frame("BaseBotRim", width, depth, 0.045, 0.045, iron_mat))

    # 3) 4 esquineros inferiores reforzados + 4 patas bajas de hierro
    objs.extend(_add_corner_guards("BaseCorner", width, depth, 0.03, is_top=False, iron_mat=iron_mat))
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            objs.append(
                _add_beveled_box(
                    f"BaseFoot_{sx}_{sy}",
                    (0.22, 0.22, 0.035),
                    (sx * (width * 0.5 - 0.18), sy * (depth * 0.5 - 0.18), 0.0175),
                    iron_mat,
                    bevel_width=0.005,
                    bevel_segments=1,
                )
            )

    # 4) Dos correas verticales de refuerzo en hierro oscuro (x = +-0.86)
    strap_w = 0.14
    strap_t = 0.026
    for sx in (-1.0, 1.0):
        x_pos = sx * (width * 0.26)
        # Frontal y trasera
        for tag, y_pos in (("F", -depth * 0.5 - strap_t * 0.4), ("B", depth * 0.5 + strap_t * 0.4)):
            objs.append(
                _add_beveled_box(
                    f"BaseStrap_{tag}_{sx}",
                    (strap_w, strap_t, base_h - 0.02),
                    (x_pos, y_pos, base_h * 0.5 + 0.01),
                    iron_mat,
                    bevel_width=0.004,
                    bevel_segments=1,
                )
            )
        # Base inferior
        objs.append(
            _add_beveled_box(
                f"BaseStrapBot_{sx}",
                (strap_w, depth + strap_t, strap_t),
                (x_pos, 0.0, 0.025),
                iron_mat,
                bevel_width=0.004,
                bevel_segments=1,
            )
        )

    # 5) Dos bisagras traseras cilíndricas de hierro en y = +depth/2, z = base_h + 0.03
    hinge_y = depth * 0.5 + 0.032
    hinge_z = base_h + 0.03
    for sx in (-1.0, 1.0):
        hx = sx * (width * 0.29)
        objs.append(
            _add_cylinder(
                f"RearHingeBarrel_{sx}",
                0.036,
                0.32,
                (hx, hinge_y, hinge_z),
                iron_mat,
                segments=12,
                rotation_euler=(0.0, math.pi * 0.5, 0.0),
            )
        )
        objs.append(
            _add_beveled_box(
                f"RearHingeLeafBase_{sx}",
                (0.28, 0.028, 0.16),
                (hx, depth * 0.5 + 0.014, hinge_z - 0.085),
                iron_mat,
                bevel_width=0.004,
                bevel_segments=1,
            )
        )

    # 6) Dos cierres/broches frontales inferiores en latón envejecido mate
    front_y = -depth * 0.5 - 0.024
    for sx in (-1.0, 1.0):
        cx = sx * (width * 0.26)
        objs.append(
            _add_beveled_box(
                f"BrassClaspBase_{sx}",
                (0.22, 0.048, 0.22),
                (cx, front_y, base_h - 0.10),
                brass_mat,
                bevel_width=0.008,
                bevel_segments=1,
            )
        )
        # Botón de pestillo
        objs.append(
            _add_beveled_box(
                f"BrassClaspButton_{sx}",
                (0.09, 0.032, 0.065),
                (cx, front_y - 0.025, base_h - 0.11),
                brass_mat,
                bevel_width=0.005,
                bevel_segments=1,
            )
        )

    # 7) Emblema ocultista frontal en latón envejecido mate (rombo biselado + ojo/estrella central)
    objs.append(
        _add_beveled_box(
            "FrontOccultDiamondOuter",
            (0.28, 0.034, 0.28),
            (0.0, front_y - 0.005, base_h * 0.54),
            brass_mat,
            bevel_width=0.008,
            bevel_segments=1,
            rotation_euler=(0.0, math.pi * 0.25, 0.0),
        )
    )
    objs.append(
        _add_beveled_box(
            "FrontOccultDiamondInner",
            (0.17, 0.038, 0.17),
            (0.0, front_y - 0.012, base_h * 0.54),
            iron_mat,
            bevel_width=0.004,
            bevel_segments=1,
            rotation_euler=(0.0, math.pi * 0.25, 0.0),
        )
    )
    objs.append(
        _add_cylinder(
            "FrontOccultCore",
            0.048,
            0.044,
            (0.0, front_y - 0.016, base_h * 0.54),
            brass_mat,
            segments=12,
            rotation_euler=(math.pi * 0.5, 0.0, 0.0),
        )
    )

    return objs


def _build_briefcase_lid(
    width: float,
    depth: float,
    base_h: float,
    lid_h: float,
    leather_mat: bpy.types.Material,
    interior_mat: bpy.types.Material,
    iron_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    objs: list[bpy.types.Object] = []
    wall = 0.10
    z_seam = base_h + 0.03
    z_top = z_seam + lid_h

    # 1) Tapa hueca rígida de cuero oscuro mate
    objs.extend(_add_hollow_shell("LidShell", width, depth, lid_h, wall, z_seam, "bottom", leather_mat, interior_mat))

    # 2) Marco perimetral inferior de encaje + esquineros superiores de hierro cepillado
    objs.extend(_add_perimeter_frame("LidBotRim", width, depth, z_seam + 0.025, 0.052, iron_mat))
    objs.extend(_add_corner_guards("LidCorner", width, depth, z_top, is_top=True, iron_mat=iron_mat))

    # 3) Correas de hierro continuando sobre el techo de la tapa
    strap_w = 0.14
    strap_t = 0.026
    for sx in (-1.0, 1.0):
        x_pos = sx * (width * 0.26)
        # Techo
        objs.append(
            _add_beveled_box(
                f"LidStrapTop_{sx}",
                (strap_w, depth + strap_t, strap_t),
                (x_pos, 0.0, z_top + strap_t * 0.35),
                iron_mat,
                bevel_width=0.004,
                bevel_segments=1,
            )
        )
        # Cara frontal y trasera de la tapa
        for tag, y_pos in (("F", -depth * 0.5 - strap_t * 0.4), ("B", depth * 0.5 + strap_t * 0.4)):
            objs.append(
                _add_beveled_box(
                    f"LidStrap_{tag}_{sx}",
                    (strap_w, strap_t, lid_h),
                    (x_pos, y_pos, z_seam + lid_h * 0.5),
                    iron_mat,
                    bevel_width=0.004,
                    bevel_segments=1,
                )
            )

    # 4) Hojas superiores de las bisagras traseras
    for sx in (-1.0, 1.0):
        hx = sx * (width * 0.29)
        objs.append(
            _add_beveled_box(
                f"RearHingeLeafLid_{sx}",
                (0.28, 0.028, 0.14),
                (hx, depth * 0.5 + 0.014, z_seam + 0.075),
                iron_mat,
                bevel_width=0.004,
                bevel_segments=1,
            )
        )

    # 5) Dos lengüetas/cierres frontales superiores de latón envejecido mate
    front_y = -depth * 0.5 - 0.028
    for sx in (-1.0, 1.0):
        cx = sx * (width * 0.26)
        objs.append(
            _add_beveled_box(
                f"BrassClaspLid_{sx}",
                (0.19, 0.044, 0.18),
                (cx, front_y, z_seam + 0.05),
                brass_mat,
                bevel_width=0.007,
                bevel_segments=1,
            )
        )
        # Lengüeta de cierre que solapa ligeramente la costura frontal
        objs.append(
            _add_beveled_box(
                f"BrassClaspTongue_{sx}",
                (0.11, 0.028, 0.12),
                (cx, front_y - 0.018, z_seam - 0.02),
                brass_mat,
                bevel_width=0.005,
                bevel_segments=1,
            )
        )

    # 6) Asa rígida superior de transporte (bases y soportes en latón envejecido + barra ergonómica)
    handle_span = 0.88
    handle_h = 0.24
    for sx in (-1.0, 1.0):
        # Placa de anclaje en el techo de la tapa
        objs.append(
            _add_beveled_box(
                f"HandlePlate_{sx}",
                (0.18, 0.22, 0.032),
                (sx * (handle_span * 0.5), 0.0, z_top + 0.02),
                brass_mat,
                bevel_width=0.006,
                bevel_segments=1,
            )
        )
        # Pilar vertical rígido de latón
        objs.append(
            _add_beveled_box(
                f"HandlePost_{sx}",
                (0.068, 0.082, handle_h),
                (sx * (handle_span * 0.5), 0.0, z_top + 0.02 + handle_h * 0.5),
                brass_mat,
                bevel_width=0.010,
                bevel_segments=2,
            )
        )
    # Travesaño superior rígido (extremos en latón + empuñadura central forrada en cuero)
    grip_z = z_top + 0.02 + handle_h
    objs.append(
        _add_beveled_box(
            "HandleBarBrassCore",
            (handle_span + 0.08, 0.078, 0.072),
            (0.0, 0.0, grip_z),
            brass_mat,
            bevel_width=0.018,
            bevel_segments=2,
        )
    )
    objs.append(
        _add_beveled_box(
            "HandleLeatherGrip",
            (handle_span * 0.62, 0.098, 0.094),
            (0.0, 0.0, grip_z),
            leather_mat,
            bevel_width=0.024,
            bevel_segments=2,
        )
    )

    # 7) Emblema ocultista geométrico fino en latón envejecido sobre el techo (alrededor del asa)
    emblem_z = z_top + 0.016
    for rot_z in (0.0, math.pi * 0.25):
        # Marco fino de rombo/octágono formado por 4 barras delgadas
        bar_len = 1.18 if rot_z == 0.0 else 0.96
        bar_w = 0.032
        half = bar_len * 0.5
        for tag, pos, dims in (
            ("N", (0.0, half, emblem_z), (bar_len, bar_w, 0.022)),
            ("S", (0.0, -half, emblem_z), (bar_len, bar_w, 0.022)),
            ("E", (half, 0.0, emblem_z), (bar_w, bar_len, 0.022)),
            ("W", (-half, 0.0, emblem_z), (bar_w, bar_len, 0.022)),
        ):
            # Aplica rotación en Z alrededor del origen del techo
            c, s = math.cos(rot_z), math.sin(rot_z)
            rx = pos[0] * c - pos[1] * s
            ry = pos[0] * s + pos[1] * c
            objs.append(
                _add_beveled_box(
                    f"TopEmblem_{tag}_{int(math.degrees(rot_z))}",
                    dims,
                    (rx, ry, pos[2]),
                    brass_mat,
                    bevel_width=0.004,
                    bevel_segments=1,
                    rotation_euler=(0.0, 0.0, rot_z),
                )
            )

    return objs


def _set_custom_pivot(obj: bpy.types.Object, pivot_world: Vector) -> None:
    """Traslada la geometría para situar `pivot_world` exactamente en `(0, 0, 0)`."""
    roblox_optimizer._select_only([obj], active=obj)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.location = -pivot_world
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)


def main() -> None:
    config = roblox_optimizer.load_config_json()
    output_path = config["output_path"]
    params = config.get("params", {})

    part = str(params.get("part", "base")).strip().lower()
    if part not in ("base", "lid"):
        raise ValueError(f"Parámetro 'part' inválido para victorian_briefcase: {part!r}. Usa 'base' o 'lid'.")

    target_size = float(params.get("target_size_studs", 3.4))
    max_triangles = int(params.get("max_triangles", 6000))
    texture_size = int(params.get("texture_size", 1024))

    # Dimensiones calibradas directamente a target_size_studs de ancho total (incluyendo esquineros).
    # Esquineros sobresalen ~0.044 por lado -> width_body = target_size - 0.055.
    scale_k = target_size / 3.4
    width = 3.345 * scale_k
    depth = 2.24 * scale_k
    base_h = 0.90 * scale_k
    lid_h = 0.40 * scale_k

    roblox_optimizer.clear_scene()

    leather_mat = _create_matte_leather_material()
    interior_mat = _create_interior_lining_material()
    iron_mat = _create_brushed_iron_material()
    brass_mat = _create_aged_brass_material()

    if part == "base":
        parts = _build_briefcase_base(width, depth, base_h, leather_mat, interior_mat, iron_mat, brass_mat)
        mesh_obj = roblox_optimizer.join_objects(parts, name="SealedBriefcaseBase")
        roblox_optimizer.set_pivot(mesh_obj, pivot="bottom")
    else:
        parts = _build_briefcase_lid(width, depth, base_h, lid_h, leather_mat, interior_mat, iron_mat, brass_mat)
        mesh_obj = roblox_optimizer.join_objects(parts, name="SealedBriefcaseLid")
        # Pivote exacto en el eje trasero de la bisagra (x=0, y=+depth/2 + 0.032, z=base_h + 0.03)
        # para rotar limpiamente 0° -> 65° en Roblox Luau.
        hinge_pivot = Vector((0.0, depth * 0.5 + 0.032, base_h + 0.03))
        _set_custom_pivot(mesh_obj, hinge_pivot)

    # Calibración fina uniforme al target_size_studs manteniendo el pivote exacto en origen.
    roblox_optimizer._select_only([mesh_obj], active=mesh_obj)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bbox_world = [mesh_obj.matrix_world @ Vector(corner) for corner in mesh_obj.bound_box]
    max_x = max(v.x for v in bbox_world) - min(v.x for v in bbox_world)
    if max_x > 1e-6 and abs(max_x - target_size) > 1e-4:
        factor = target_size / max_x
        mesh_obj.scale = (factor, factor, factor)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    roblox_optimizer.decimate_if_needed(mesh_obj, max_triangles=max_triangles)
    roblox_optimizer.recalculate_normals_outward(mesh_obj)
    roblox_optimizer.bake_multimaterial_pbr(
        mesh_obj,
        texture_size=texture_size,
        material_name=f"RobloxPBR_Briefcase_{part}",
    )
    roblox_optimizer.export_glb(mesh_obj, output_path)


if __name__ == "__main__":
    main()
