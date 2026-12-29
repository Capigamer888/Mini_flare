"""Generadores paramétricos de mallas 3D para VFX de Roblox exportables a `.obj`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import trimesh

MAX_TRIANGLES = 5000


def _as_float(params: dict[str, Any], key: str, default: float) -> float:
    raw = params.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El parámetro '{key}' debe ser numérico (recibido: {raw!r}).") from exc
    if not math.isfinite(value):
        raise ValueError(f"El parámetro '{key}' debe ser un número finito.")
    return value


def _as_int(params: dict[str, Any], key: str, default: int) -> int:
    raw = params.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"El parámetro '{key}' debe ser un entero (recibido: {raw!r}).")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El parámetro '{key}' debe ser un entero (recibido: {raw!r}).") from exc
    if isinstance(raw, float) and not raw.is_integer():
        raise ValueError(f"El parámetro '{key}' debe ser un entero (recibido: {raw!r}).")
    return value


def _compute_vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    seam_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Calcula normales suaves por vértice ponderadas por área en puro NumPy."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    accum = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(accum, faces[:, 0], face_normals)
    np.add.at(accum, faces[:, 1], face_normals)
    np.add.at(accum, faces[:, 2], face_normals)

    # Mezcla normales en costuras UV (u=0 y u=1) para evitar líneas de sombreado.
    if seam_pairs is not None and len(seam_pairs) > 0:
        idx_a = seam_pairs[:, 0]
        idx_b = seam_pairs[:, 1]
        blended = accum[idx_a] + accum[idx_b]
        accum[idx_a] = blended
        accum[idx_b] = blended

    lengths = np.linalg.norm(accum, axis=1, keepdims=True)
    safe_lengths = np.where(lengths > 1e-12, lengths, 1.0)
    normals = accum / safe_lengths

    zero_mask = lengths[:, 0] <= 1e-12
    if np.any(zero_mask):
        normals[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return normals


def _build_trimesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    *,
    seam_pairs: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """Construye un ``trimesh.Trimesh`` preservando vértices de costura UV y normales."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    texcoords = np.asarray(uvs, dtype=np.float64)

    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError("La malla generada no contiene vértices válidos.")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError("La malla generada no contiene caras trianguladas válidas.")
    if texcoords.shape != (len(verts), 2):
        raise ValueError("Las coordenadas UV deben coincidir con el número de vértices.")
    if len(tris) >= MAX_TRIANGLES:
        raise ValueError(
            f"La malla generada tiene {len(tris)} triángulos y excede el límite "
            f"de {MAX_TRIANGLES} triángulos recomendado para VFX en Roblox."
        )

    vertex_normals = _compute_vertex_normals(verts, tris, seam_pairs=seam_pairs)
    visual = trimesh.visual.TextureVisuals(uv=texcoords)
    return trimesh.Trimesh(
        vertices=verts,
        faces=tris,
        vertex_normals=vertex_normals,
        visual=visual,
        process=False,
    )


def _grid_to_trimesh(
    positions: np.ndarray,
    uvs: np.ndarray,
    *,
    flip_winding: bool = False,
    wrap_u_normals: bool = False,
) -> trimesh.Trimesh:
    """Triangula una malla paramétrica regular ``(n_v, n_u, 3)`` con UVs ``(n_v, n_u, 2)``."""
    n_v, n_u, _ = positions.shape
    row_idx = np.arange(n_v - 1, dtype=np.int64)[:, None]
    col_idx = np.arange(n_u - 1, dtype=np.int64)[None, :]

    v00 = row_idx * n_u + col_idx
    v01 = v00 + 1
    v10 = (row_idx + 1) * n_u + col_idx
    v11 = v10 + 1

    if flip_winding:
        tri_a = np.stack([v00, v11, v01], axis=-1)
        tri_b = np.stack([v00, v10, v11], axis=-1)
    else:
        tri_a = np.stack([v00, v01, v11], axis=-1)
        tri_b = np.stack([v00, v11, v10], axis=-1)

    faces = np.concatenate([tri_a.reshape(-1, 3), tri_b.reshape(-1, 3)], axis=0)
    seam_pairs = None
    if wrap_u_normals:
        rows = np.arange(n_v, dtype=np.int64)
        seam_pairs = np.stack([rows * n_u, rows * n_u + (n_u - 1)], axis=-1)
    return _build_trimesh(
        positions.reshape(-1, 3),
        faces,
        uvs.reshape(-1, 2),
        seam_pairs=seam_pairs,
    )


def generate_slash_arc(
    *,
    radius: float = 3.0,
    thickness: float = 1.2,
    angle_deg: float = 180.0,
    curvature: float = 0.25,
    segments: int = 32,
) -> trimesh.Trimesh:
    """Genera un arco de corte afilado (media luna 3D) con UVs limpios.

    - ``U`` recorre el arco de corte ``[0, 1]`` para desplazar texturas a lo largo del tajo.
    - ``V`` recorre el grosor de la hoja ``[0, 1]`` desde el borde interno al filo externo.
    """
    if radius <= 0:
        raise ValueError("'radius' debe ser mayor que 0.")
    if thickness <= 0:
        raise ValueError("'thickness' debe ser mayor que 0.")
    if not (0 < angle_deg <= 360.0):
        raise ValueError("'angle_deg' debe estar en el rango (0, 360].")
    if segments < 3:
        raise ValueError("'segments' debe ser al menos 3.")

    width_segments = 4
    u_vals = np.linspace(0.0, 1.0, segments + 1)
    v_vals = np.linspace(0.0, 1.0, width_segments + 1)

    uu, vv = np.meshgrid(u_vals, v_vals)  # (n_v, n_u)
    half_angle = math.radians(angle_deg) * 0.5
    theta = (uu - 0.5) * 2.0 * half_angle

    # Perfil afilado en los extremos del tajo sin colapsar triángulos a área cero.
    taper_u = 0.05 + 0.95 * np.power(np.clip(np.sin(np.pi * uu), 0.0, 1.0), 0.65)
    local_width = np.minimum(thickness * taper_u, radius * 0.95)
    r_inner = radius - local_width
    r = r_inner + vv * local_width

    x = r * np.cos(theta)
    z = -r * np.sin(theta)
    # Curvatura transversal de la hoja + ligero arqueo a lo largo del barrido.
    y = curvature * thickness * (np.sin(np.pi * vv) * taper_u + 0.35 * np.sin(np.pi * uu))

    positions = np.stack([x, y, z], axis=-1)
    uvs = np.stack([uu, vv], axis=-1)
    return _grid_to_trimesh(positions, uvs, flip_winding=True, wrap_u_normals=True)


def generate_twisted_beam(
    *,
    length: float = 10.0,
    twists: float = 2.0,
    radius: float = 0.6,
    taper: float = 0.5,
    segments: int = 48,
) -> trimesh.Trimesh:
    """Genera una cinta/rayo helicoidal retorcido a lo largo del eje ``+Y``.

    - ``U`` recorre el ancho de la cinta ``[0, 1]``.
    - ``V`` recorre la longitud del rayo ``[0, 1]`` para scroll continuo de energía.
    """
    if length <= 0:
        raise ValueError("'length' debe ser mayor que 0.")
    if radius <= 0:
        raise ValueError("'radius' debe ser mayor que 0.")
    if not (0.0 <= taper <= 1.0):
        raise ValueError("'taper' debe estar entre 0.0 y 1.0.")
    if segments < 3:
        raise ValueError("'segments' debe ser al menos 3.")

    cross_segments = 4
    u_vals = np.linspace(0.0, 1.0, cross_segments + 1)
    v_vals = np.linspace(0.0, 1.0, segments + 1)

    uu, vv = np.meshgrid(u_vals, v_vals)  # (n_v, n_u)
    s = 2.0 * uu - 1.0  # [-1, 1] a través de la cinta

    # Mantiene una punta mínima no degenerada incluso con taper=1.0.
    scale = np.maximum(0.05, 1.0 - taper * vv)
    local_r = radius * scale

    lx = s * local_r
    # Ligera concavidad transversal para volumen desde cualquier ángulo.
    lz = 0.25 * local_r * (1.0 - s * s)

    phi = vv * twists * 2.0 * np.pi
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)

    x = lx * cos_p - lz * sin_p
    z = lx * sin_p + lz * cos_p
    y = vv * length

    positions = np.stack([x, y, z], axis=-1)
    uvs = np.stack([uu, vv], axis=-1)
    return _grid_to_trimesh(positions, uvs, flip_winding=False)


def generate_shockwave_ring(
    *,
    inner_radius: float = 1.5,
    outer_radius: float = 3.5,
    height: float = 0.6,
    segments: int = 36,
) -> trimesh.Trimesh:
    """Genera un anillo de onda expansiva con perfil biselado sobre el plano XZ.

    - ``U`` envuelve el anillo ``[0, 1]`` con vértices de costura dedicados.
    - ``V`` recorre el perfil radial desde el borde interno al borde externo ``[0, 1]``.
    """
    if inner_radius <= 0:
        raise ValueError("'inner_radius' debe ser mayor que 0.")
    if outer_radius <= inner_radius:
        raise ValueError("'outer_radius' debe ser mayor que 'inner_radius'.")
    if height < 0:
        raise ValueError("'height' debe ser mayor o igual que 0.")
    if segments < 3:
        raise ValueError("'segments' debe ser al menos 3.")

    # Perfil biselado de 5 puntos: base interna -> hombro -> cresta -> pendiente -> faldón externo.
    r_frac = np.array([0.0, 0.18, 0.45, 0.78, 1.0], dtype=np.float64)
    y_frac = np.array([0.0, 0.85, 1.00, 0.55, 0.0], dtype=np.float64)
    v_vals = np.linspace(0.0, 1.0, len(r_frac))
    u_vals = np.linspace(0.0, 1.0, segments + 1)

    uu, vv = np.meshgrid(u_vals, v_vals)  # (5, segments + 1)
    radii = (inner_radius + r_frac * (outer_radius - inner_radius))[:, None]
    heights = (y_frac * height)[:, None]

    theta = uu * 2.0 * np.pi
    x = radii * np.cos(theta)
    z = -radii * np.sin(theta)
    y = np.broadcast_to(heights, x.shape).copy()

    # Fuerza coincidencia exacta en la costura UV (u=0 y u=1).
    x[:, -1] = x[:, 0]
    y[:, -1] = y[:, 0]
    z[:, -1] = z[:, 0]

    positions = np.stack([x, y, z], axis=-1)
    uvs = np.stack([uu, vv], axis=-1)
    return _grid_to_trimesh(positions, uvs, flip_winding=True, wrap_u_normals=True)


def generate_impact_spikes(
    *,
    count: int = 12,
    radius: float = 2.0,
    min_height: float = 1.0,
    max_height: float = 3.0,
    seed: int = 42,
) -> trimesh.Trimesh:
    """Genera una corona de picos irregulares radiales para impactos, explosiones o hielo.

    - ``U`` envuelve cada pico ``[0, 1]``.
    - ``V`` asciende desde la base ``0.0`` hasta la punta ``1.0``.
    """
    if count < 1:
        raise ValueError("'count' debe ser al menos 1.")
    if radius <= 0:
        raise ValueError("'radius' debe ser mayor que 0.")
    if min_height <= 0:
        raise ValueError("'min_height' debe ser mayor que 0.")
    if max_height < min_height:
        raise ValueError("'max_height' debe ser mayor o igual que 'min_height'.")

    sides = 5
    rng = np.random.default_rng(seed)

    all_vertices: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    vertex_offset = 0

    angles = np.linspace(0.0, 2.0 * np.pi, sides + 1)
    u_ring = np.linspace(0.0, 1.0, sides + 1)
    base_width_ref = max(0.14, (2.0 * np.pi * radius / max(count, 4)) * 0.42)

    for idx in range(count):
        azimuth = (2.0 * np.pi * idx / count) + rng.uniform(-0.18, 0.18) * (2.0 * np.pi / count)
        radial_dist = radius * rng.uniform(0.84, 1.16)
        spike_height = rng.uniform(min_height, max_height)
        base_r = base_width_ref * rng.uniform(0.75, 1.25)
        tilt = rng.uniform(0.25, 0.65)
        spin = rng.uniform(0.0, 2.0 * np.pi)

        # Centro de la base en el plano XZ.
        origin = np.array(
            [radial_dist * math.cos(azimuth), 0.0, -radial_dist * math.sin(azimuth)],
            dtype=np.float64,
        )

        # Eje del pico inclinado radialmente hacia afuera y arriba.
        axis_y = np.array(
            [
                math.sin(tilt) * math.cos(azimuth),
                math.cos(tilt),
                -math.sin(tilt) * math.sin(azimuth),
            ],
            dtype=np.float64,
        )
        axis_y /= np.linalg.norm(axis_y)

        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(axis_y, ref))) > 0.99:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        axis_x = np.cross(ref, axis_y)
        axis_x /= np.linalg.norm(axis_x)
        axis_z = np.cross(axis_x, axis_y)  # Base ortonormal dextrógira: X x Y = Z.

        # Irregularidad facetada por lado del cristal/pico.
        side_jitter = rng.uniform(0.82, 1.18, size=sides)
        side_jitter = np.append(side_jitter, side_jitter[0])
        mid_jitter = rng.uniform(0.80, 1.15, size=sides)
        mid_jitter = np.append(mid_jitter, mid_jitter[0])

        theta = angles + spin
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        # Anillo base (v = 0.0)
        r0 = base_r * side_jitter
        ring0 = np.stack([r0 * cos_t, np.zeros_like(r0), -r0 * sin_t], axis=-1)
        ring0[-1] = ring0[0]

        # Anillo intermedio ligeramente desplazado para silueta quebrada (v = 0.55)
        bend_x = rng.uniform(-0.12, 0.12) * base_r
        bend_z = rng.uniform(-0.12, 0.12) * base_r
        r1 = base_r * 0.48 * mid_jitter
        ring1 = np.stack(
            [
                bend_x + r1 * cos_t,
                np.full_like(r1, spike_height * 0.55),
                bend_z - r1 * sin_t,
            ],
            axis=-1,
        )
        ring1[-1] = ring1[0]

        # Punta afilada (un vértice UV dedicado por cara superior para evitar distorsión UV)
        tip_local = np.array([0.0, spike_height, 0.0], dtype=np.float64)
        tips = np.repeat(tip_local[None, :], sides, axis=0)

        local_verts = np.concatenate([ring0, ring1, tips], axis=0)
        basis = np.stack([axis_x, axis_y, axis_z], axis=0)  # filas = ejes locales
        world_verts = origin + local_verts @ basis

        uv0 = np.stack([u_ring, np.zeros_like(u_ring)], axis=-1)
        uv1 = np.stack([u_ring, np.full_like(u_ring, 0.55)], axis=-1)
        uv_tips = np.stack([(np.arange(sides) + 0.5) / sides, np.ones(sides)], axis=-1)
        spike_uvs = np.concatenate([uv0, uv1, uv_tips], axis=0)

        n_ring = sides + 1
        j = np.arange(sides, dtype=np.int64)
        b0 = vertex_offset + j
        b1 = vertex_offset + j + 1
        m0 = vertex_offset + n_ring + j
        m1 = vertex_offset + n_ring + j + 1
        ap = vertex_offset + 2 * n_ring + j

        lower_a = np.stack([b0, b1, m1], axis=-1)
        lower_b = np.stack([b0, m1, m0], axis=-1)
        upper = np.stack([m0, m1, ap], axis=-1)

        all_vertices.append(world_verts)
        all_uvs.append(spike_uvs)
        all_faces.append(np.concatenate([lower_a, lower_b, upper], axis=0))
        vertex_offset += len(world_verts)

    return _build_trimesh(
        np.concatenate(all_vertices, axis=0),
        np.concatenate(all_faces, axis=0),
        np.concatenate(all_uvs, axis=0),
    )


def _dome_displacement(
    unit_dirs: np.ndarray,
    *,
    noise_strength: float,
    seed: int,
) -> np.ndarray:
    """Evalúa desplazamiento facetado/agrietado determinista sobre la esfera unitaria."""
    if noise_strength == 0.0:
        return np.ones(len(unit_dirs), dtype=np.float64)

    rng = np.random.default_rng(seed)
    wave_count = 6
    wave_dirs = rng.normal(size=(wave_count, 3))
    wave_dirs /= np.linalg.norm(wave_dirs, axis=1, keepdims=True)
    freqs = rng.uniform(2.5, 6.0, size=wave_count)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=wave_count)

    proj = (unit_dirs @ wave_dirs.T) * freqs + phases
    smooth_waves = np.sin(proj).mean(axis=-1)
    # Término de crestas/grietas agudas en V para escudos o explosiones fracturadas.
    crack_ridges = (1.0 - np.abs(np.sin(proj * 1.4))).mean(axis=-1) - 0.5
    combined = 0.45 * smooth_waves + 0.55 * crack_ridges
    return np.clip(1.0 + noise_strength * combined, 0.25, 2.5)


def generate_cracked_dome(
    *,
    radius: float = 3.0,
    subdivisions: int = 3,
    noise_strength: float = 0.08,
    seed: int = 42,
) -> trimesh.Trimesh:
    """Genera un domo semiesférico optimizado con desplazamiento agrietado y UVs limpios.

    - ``U`` gira alrededor del domo ``[0, 1]`` sin costuras abiertas.
    - ``V`` asciende desde el ecuador ``0.0`` hasta el cenit ``1.0``.
    """
    if radius <= 0:
        raise ValueError("'radius' debe ser mayor que 0.")
    if subdivisions < 1:
        raise ValueError("'subdivisions' debe ser al menos 1.")
    if noise_strength < 0:
        raise ValueError("'noise_strength' debe ser mayor o igual que 0.")

    rings = 4 * subdivisions
    sectors = 8 * subdivisions
    n_cols = sectors + 1

    # Anillos desde el ecuador (i=0) hasta el anillo previo al polo (i=rings-1).
    v_rings = np.linspace(0.0, 1.0, rings + 1)[:-1]  # longitud = rings
    u_cols = np.linspace(0.0, 1.0, n_cols)

    uu, vv = np.meshgrid(u_cols, v_rings)  # (rings, n_cols)
    phi = uu * 2.0 * np.pi
    elev = vv * (0.5 * np.pi)

    nx = np.cos(elev) * np.cos(phi)
    ny = np.sin(elev)
    nz = -np.cos(elev) * np.sin(phi)

    # Exactitud en la costura u=0 / u=1 antes de evaluar el ruido 3D.
    nx[:, -1] = nx[:, 0]
    ny[:, -1] = ny[:, 0]
    nz[:, -1] = nz[:, 0]

    ring_dirs = np.stack([nx, ny, nz], axis=-1).reshape(-1, 3)
    ring_scales = _dome_displacement(ring_dirs, noise_strength=noise_strength, seed=seed)
    ring_verts = ring_dirs * (radius * ring_scales[:, None])
    ring_uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2)

    # Polo superior: mismo punto 3D para cada sector con U centrado para triángulos limpios.
    pole_dir = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    pole_scale = _dome_displacement(pole_dir, noise_strength=noise_strength, seed=seed)[0]
    pole_pos = pole_dir[0] * (radius * pole_scale)
    apex_verts = np.repeat(pole_pos[None, :], sectors, axis=0)
    apex_uvs = np.stack([(np.arange(sectors) + 0.5) / sectors, np.ones(sectors)], axis=-1)

    vertices = np.concatenate([ring_verts, apex_verts], axis=0)
    uvs = np.concatenate([ring_uvs, apex_uvs], axis=0)

    # Caras del cuerpo del domo (rings - 1 bandas de quads triangulados).
    row_idx = np.arange(rings - 1, dtype=np.int64)[:, None]
    col_idx = np.arange(sectors, dtype=np.int64)[None, :]
    v00 = row_idx * n_cols + col_idx
    v01 = v00 + 1
    v10 = (row_idx + 1) * n_cols + col_idx
    v11 = v10 + 1

    body_a = np.stack([v00, v01, v11], axis=-1).reshape(-1, 3)
    body_b = np.stack([v00, v11, v10], axis=-1).reshape(-1, 3)

    # Casquete superior hacia el cenit.
    top_row_start = (rings - 1) * n_cols
    apex_start = rings * n_cols
    j = np.arange(sectors, dtype=np.int64)
    cap_faces = np.stack([top_row_start + j, top_row_start + j + 1, apex_start + j], axis=-1)

    faces = np.concatenate([body_a, body_b, cap_faces], axis=0)
    seam_rows = np.arange(rings, dtype=np.int64)
    seam_pairs = np.stack([seam_rows * n_cols, seam_rows * n_cols + sectors], axis=-1)
    return _build_trimesh(vertices, faces, uvs, seam_pairs=seam_pairs)


def _dispatch_slash_arc(params: dict[str, Any]) -> trimesh.Trimesh:
    return generate_slash_arc(
        radius=_as_float(params, "radius", 3.0),
        thickness=_as_float(params, "thickness", 1.2),
        angle_deg=_as_float(params, "angle_deg", 180.0),
        curvature=_as_float(params, "curvature", 0.25),
        segments=_as_int(params, "segments", 32),
    )


def _dispatch_twisted_beam(params: dict[str, Any]) -> trimesh.Trimesh:
    return generate_twisted_beam(
        length=_as_float(params, "length", 10.0),
        twists=_as_float(params, "twists", 2.0),
        radius=_as_float(params, "radius", 0.6),
        taper=_as_float(params, "taper", 0.5),
        segments=_as_int(params, "segments", 48),
    )


def _dispatch_shockwave_ring(params: dict[str, Any]) -> trimesh.Trimesh:
    return generate_shockwave_ring(
        inner_radius=_as_float(params, "inner_radius", 1.5),
        outer_radius=_as_float(params, "outer_radius", 3.5),
        height=_as_float(params, "height", 0.6),
        segments=_as_int(params, "segments", 36),
    )


def _dispatch_impact_spikes(params: dict[str, Any]) -> trimesh.Trimesh:
    return generate_impact_spikes(
        count=_as_int(params, "count", 12),
        radius=_as_float(params, "radius", 2.0),
        min_height=_as_float(params, "min_height", 1.0),
        max_height=_as_float(params, "max_height", 3.0),
        seed=_as_int(params, "seed", 42),
    )


def _dispatch_cracked_dome(params: dict[str, Any]) -> trimesh.Trimesh:
    return generate_cracked_dome(
        radius=_as_float(params, "radius", 3.0),
        subdivisions=_as_int(params, "subdivisions", 3),
        noise_strength=_as_float(params, "noise_strength", 0.08),
        seed=_as_int(params, "seed", 42),
    )


SHAPE_GENERATORS: dict[str, Callable[[dict[str, Any]], trimesh.Trimesh]] = {
    "slash_arc": _dispatch_slash_arc,
    "twisted_beam": _dispatch_twisted_beam,
    "shockwave_ring": _dispatch_shockwave_ring,
    "impact_spikes": _dispatch_impact_spikes,
    "cracked_dome": _dispatch_cracked_dome,
}


def build_mesh(params: dict[str, Any]) -> trimesh.Trimesh:
    """Construye y devuelve el objeto ``trimesh.Trimesh`` para ``params["shape"]``."""
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    shape = params.get("shape")
    if not isinstance(shape, str) or shape not in SHAPE_GENERATORS:
        available = ", ".join(sorted(SHAPE_GENERATORS))
        raise ValueError(
            f"Forma de malla inválida o faltante: {shape!r}. "
            f"Valores soportados en params['shape']: {available}."
        )
    return SHAPE_GENERATORS[shape](params)


def export_mesh_obj(mesh: trimesh.Trimesh, output_path: Path | str) -> Path:
    """Exporta una malla triangulada a formato ``.obj`` garantizando normales y UVs (``vt``)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    obj_text = trimesh.exchange.obj.export_obj(
        mesh,
        include_normals=True,
        include_texture=True,
        write_texture=False,
    )
    if not isinstance(obj_text, str):
        obj_text = obj_text.decode("utf-8")

    # Elimina referencias mtllib/usemtl sin archivo .mtl asociado para un .obj autocontenido en Roblox.
    clean_lines = [
        line
        for line in obj_text.splitlines()
        if not line.startswith(("mtllib ", "usemtl "))
    ]
    target.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    return target


def generate(params: dict[str, Any], output_path: Path | str) -> Path:
    """Punto de entrada estándar invocado por ``vfxcli bake``.

    Lee ``params["shape"]`` para despachar al generador paramétrico correspondiente
    y exporta la malla resultante en ``output_path`` (formato ``.obj`` con UVs).
    """
    mesh = build_mesh(params)
    return export_mesh_obj(mesh, output_path)
