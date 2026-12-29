"""Generadores procedurales vectorizados de flipbooks y texturas PNG RGBA para Roblox VFX."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

VALID_GRIDS = (1, 4, 8)
VALID_COLOR_MODES = ("tintable", "colored")
DEFAULT_SIZE = 1024
DEFAULT_PRIMARY_COLOR = "#FFE066"
DEFAULT_SECONDARY_COLOR = "#CC2900"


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


def _parse_grid(params: dict[str, Any], default: int = 4) -> int:
    """Normaliza `grid` aceptando enteros (`1`, `4`, `8`) o listas cuadradas (`[4, 4]`)."""
    raw = params.get("grid", default)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or raw[0] != raw[1]:
            raise ValueError(
                f"El parámetro 'grid' debe ser un entero (1, 4 u 8) o par cuadrado (recibido: {raw!r})."
            )
        raw = raw[0]
    grid = _as_int({"grid": raw}, "grid", default)
    if grid not in VALID_GRIDS:
        valid = ", ".join(str(g) for g in VALID_GRIDS)
        raise ValueError(f"El parámetro 'grid' debe ser uno de {{{valid}}} (recibido: {grid}).")
    return grid


def _parse_color(value: Any, field_name: str) -> np.ndarray:
    """Convierte un color RGB `[r, g, b]` o hexadecimal (`#RRGGBB` / `#RGB`) a float32 `[0, 1]`."""
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) != 6:
            raise ValueError(f"Color hexadecimal inválido en '{field_name}': {value!r}.")
        try:
            rgb = (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
        except ValueError as exc:
            raise ValueError(f"Color hexadecimal inválido en '{field_name}': {value!r}.") from exc
        return np.array(rgb, dtype=np.float32) / np.float32(255.0)

    if isinstance(value, (list, tuple)) and len(value) == 3:
        channels: list[float] = []
        for ch in value:
            if isinstance(ch, bool) or not isinstance(ch, (int, float)):
                raise ValueError(f"Canal RGB inválido en '{field_name}': {value!r}.")
            if not (0 <= ch <= 255):
                raise ValueError(f"Cada canal RGB de '{field_name}' debe estar entre 0 y 255.")
            channels.append(float(ch) / 255.0)
        return np.array(channels, dtype=np.float32)

    raise ValueError(
        f"El parámetro '{field_name}' debe ser un color hex ('#RRGGBB') o tupla RGB [r, g, b] "
        f"(recibido: {value!r})."
    )


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Interpolación Hermite suave vectorizada en float32."""
    denom = np.float32(edge1 - edge0)
    t = np.clip((x - np.float32(edge0)) / denom, np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _fade(t: np.ndarray) -> np.ndarray:
    """Curva quíntica C2 para ruido de valor sin artefactos de rejilla."""
    return t * t * t * (t * (t * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))


class _PeriodicFBM3D:
    """Ruido fractal (fBm) 3D periódico en NumPy float32.

    La interpolación temporal a lo largo de Z se realiza sobre la retícula pequeña
    antes de muestrear píxeles 2D, logrando morfeo 3D fluido al coste de ruido 2D.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        base_freq_x: int = 4,
        base_freq_y: int = 4,
        base_freq_z: int = 3,
        octaves: int = 4,
        persistence: float = 0.5,
    ) -> None:
        self._octaves: list[tuple[np.ndarray, int, int, int, np.float32]] = []
        amp = 1.0
        amp_sum = 0.0
        for octave in range(octaves):
            scale = 1 << octave
            fx = max(2, base_freq_x * scale)
            fy = max(2, base_freq_y * scale)
            fz = max(2, base_freq_z + octave)
            lattice = rng.random((fz, fy, fx), dtype=np.float32)
            self._octaves.append((lattice, fx, fy, fz, np.float32(amp)))
            amp_sum += amp
            amp *= persistence
        self._inv_amp_sum = np.float32(1.0 / amp_sum)

    def sample(self, u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        """Evalúa el campo fBm en `[0, 1]` para coordenadas `(u, v)` y tiempo `t`."""
        total = np.zeros_like(u, dtype=np.float32)
        for lattice, fx, fy, fz, amp in self._octaves:
            z_coord = float(t) * fz
            iz0 = int(math.floor(z_coord)) % fz
            iz1 = (iz0 + 1) % fz
            tz = np.float32(z_coord - math.floor(z_coord))
            wz = tz * tz * tz * (tz * (tz * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))
            slice2d = lattice[iz0] * (np.float32(1.0) - wz) + lattice[iz1] * wz

            gx = u * np.float32(fx)
            gy = v * np.float32(fy)
            x0 = np.floor(gx).astype(np.int32)
            y0 = np.floor(gy).astype(np.int32)
            tx = _fade(gx - x0.astype(np.float32))
            ty = _fade(gy - y0.astype(np.float32))

            ix0 = np.mod(x0, fx)
            ix1 = np.mod(x0 + 1, fx)
            iy0 = np.mod(y0, fy)
            iy1 = np.mod(y0 + 1, fy)

            c00 = slice2d[iy0, ix0]
            c10 = slice2d[iy0, ix1]
            c01 = slice2d[iy1, ix0]
            c11 = slice2d[iy1, ix1]

            nx0 = c00 + (c10 - c00) * tx
            nx1 = c01 + (c11 - c01) * tx
            total += amp * (nx0 + (nx1 - nx0) * ty)

        return total * self._inv_amp_sum


def _cell_border_mask(
    u: np.ndarray,
    v: np.ndarray,
    *,
    hard_margin: float = 0.03,
    soft_margin: float = 0.11,
) -> np.ndarray:
    """Garantiza alfa 0 en los bordes de cada celda para evitar sangrado entre cuadros."""
    edge_dist = np.minimum(
        np.minimum(u, np.float32(1.0) - u),
        np.minimum(v, np.float32(1.0) - v),
    )
    return _smoothstep(hard_margin, soft_margin, edge_dist)


def _shade_frame(
    intensity: np.ndarray,
    alpha: np.ndarray,
    *,
    t: float,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
) -> np.ndarray:
    """Convierte `(intensity, alpha)` a píxeles `uint8` RGBA según `color_mode`."""
    clamped_a = np.clip(alpha, np.float32(0.0), np.float32(1.0))
    clamped_i = np.clip(intensity, np.float32(0.0), np.float32(1.0))

    h, w = clamped_a.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)

    if color_mode == "tintable":
        # Luminancia blanca/gris limpia sin borde negro premultiplicado para ParticleEmitter.Color.
        lum = np.clip(np.float32(0.32) + np.float32(0.68) * clamped_i, np.float32(0.0), np.float32(1.0))
        gray_u8 = np.rint(lum * np.float32(255.0)).astype(np.uint8)
        rgba[..., 0] = gray_u8
        rgba[..., 1] = gray_u8
        rgba[..., 2] = gray_u8
    else:
        # Transición de color temporal y por temperatura (núcleo caliente -> borde/final frío).
        cool_mix = np.clip(
            np.float32(0.65 * t) + np.float32(0.35) * (np.float32(1.0) - clamped_i),
            np.float32(0.0),
            np.float32(1.0),
        )
        rgb = (
            (np.float32(1.0) - cool_mix[..., None]) * primary_rgb[None, None, :]
            + cool_mix[..., None] * secondary_rgb[None, None, :]
        )
        # Ligero realce incandescente en el núcleo de mayor energía al inicio.
        hot_boost = np.power(clamped_i, np.float32(3.0)) * np.float32(0.28 * (1.0 - 0.6 * t))
        rgb = np.clip(rgb + hot_boost[..., None], np.float32(0.0), np.float32(1.0))
        rgba[..., :3] = np.rint(rgb * np.float32(255.0)).astype(np.uint8)

    rgba[..., 3] = np.rint(clamped_a * np.float32(255.0)).astype(np.uint8)
    return rgba


def _frame_times(grid: int) -> list[float]:
    """Devuelve los tiempos normalizados por cuadro (`t=0.42` para imagen estática `grid=1`)."""
    total_frames = grid * grid
    if total_frames == 1:
        return [0.42]
    return [idx / (total_frames - 1) for idx in range(total_frames)]


def _render_sheet(
    *,
    size: int,
    grid: int,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
    frame_renderer: Callable[[int, float], tuple[np.ndarray, np.ndarray]],
) -> Image.Image:
    """Ensambla los cuadros `grid x grid` en una imagen PIL RGBA de `size x size`."""
    cell_size = size // grid
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    times = _frame_times(grid)

    for idx, t in enumerate(times):
        row = idx // grid
        col = idx % grid
        intensity, alpha = frame_renderer(cell_size, t)
        rgba = _shade_frame(
            intensity,
            alpha,
            t=t,
            color_mode=color_mode,
            primary_rgb=primary_rgb,
            secondary_rgb=secondary_rgb,
        )
        y0 = row * cell_size
        x0 = col * cell_size
        canvas[y0 : y0 + cell_size, x0 : x0 + cell_size] = rgba

    return Image.fromarray(canvas, mode="RGBA")


def _pattern_evolving_slash(
    params: dict[str, Any],
    *,
    size: int,
    grid: int,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
    seed: int,
) -> Image.Image:
    """Arco de corte que nace afilado y brillante, se fractura con ruido y se disipa en brasas."""
    arc_span_deg = _as_float(params, "arc_span_deg", 150.0)
    thickness = _as_float(params, "thickness", 0.28)
    erosion_strength = _as_float(params, "erosion_strength", 1.0)
    spark_density = _as_float(params, "spark_density", 1.0)

    if not (20.0 <= arc_span_deg <= 320.0):
        raise ValueError("'arc_span_deg' debe estar entre 20 y 320 grados.")
    if thickness <= 0 or thickness > 0.8:
        raise ValueError("'thickness' debe estar en el rango (0, 0.8].")
    if erosion_strength < 0:
        raise ValueError("'erosion_strength' debe ser mayor o igual que 0.")
    if spark_density < 0:
        raise ValueError("'spark_density' debe ser mayor o igual que 0.")

    rng = np.random.default_rng(seed)
    fbm_erode = _PeriodicFBM3D(rng, base_freq_x=5, base_freq_y=5, base_freq_z=3, octaves=4)
    fbm_fine = _PeriodicFBM3D(rng, base_freq_x=10, base_freq_y=10, base_freq_z=4, octaves=3)

    # Precalcula chispas/brasas deterministas que se desprenden del arco durante la disipación.
    half_span = math.radians(arc_span_deg) * 0.5
    spark_count = max(6, int(round(30 * spark_density))) if spark_density > 0 else 0
    spark_angles = rng.uniform(-half_span * 0.92, half_span * 0.92, size=spark_count).astype(np.float32)
    spark_r0 = rng.uniform(0.46, 0.72, size=spark_count).astype(np.float32)
    spark_vr = rng.uniform(0.12, 0.34, size=spark_count).astype(np.float32)
    spark_va = rng.uniform(-0.35, 0.55, size=spark_count).astype(np.float32)
    spark_birth = rng.uniform(0.28, 0.68, size=spark_count).astype(np.float32)
    spark_size = rng.uniform(0.016, 0.042, size=spark_count).astype(np.float32)

    cell_size = size // grid
    lin = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    border_mask = _cell_border_mask(uu, vv)

    cx = np.float32(2.0) * uu - np.float32(1.0)
    cy = np.float32(2.0) * vv - np.float32(1.0)
    pivot_y = np.float32(0.36)
    dx = cx
    dy = cy - pivot_y
    r = np.hypot(dx, dy)
    angle = np.arctan2(dx, -dy)  # 0 = arriba, -pi/2 = izq, +pi/2 = der
    a_norm = (angle + np.float32(half_span)) / np.float32(2.0 * half_span)

    def render_frame(_cell: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        # 1) Barrido progresivo del arco: cabeza rápida, cola que se desprende.
        head = min(1.0, 0.42 + 1.65 * t)
        tail = max(0.0, (t - 0.16) * 0.85)

        lead_mask = _smoothstep(head + 0.06, head - 0.09, a_norm)
        tail_mask = _smoothstep(tail - 0.08, tail + 0.18, a_norm)
        span_mask = _smoothstep(-0.04, 0.06, a_norm) * _smoothstep(1.04, 0.94, a_norm)
        crescent_taper = np.power(
            np.clip(np.sin(np.float32(math.pi) * np.clip(a_norm, np.float32(0.0), np.float32(1.0))), np.float32(0.0), np.float32(1.0)),
            np.float32(0.55),
        )
        arc_env = lead_mask * tail_mask * span_mask * crescent_taper

        # 2) Expansión radial y grosor de la hoja.
        r_outer = np.float32(0.72 + 0.16 * (t ** 0.72))
        w_global = np.float32(thickness * (0.68 + 0.50 * math.sin(math.pi * min(1.0, t * 1.15))))
        local_w = np.maximum(np.float32(0.03), w_global * np.maximum(np.float32(0.10), crescent_taper))
        u_rad = (r - (r_outer - local_w)) / local_w

        outer_edge = _smoothstep(1.04, 0.84, u_rad)
        inner_edge = _smoothstep(-0.06, 0.46, u_rad)
        blade_shape = outer_edge * inner_edge * arc_env
        blade_core = _smoothstep(0.52, 0.90, u_rad) * _smoothstep(1.02, 0.88, u_rad) * arc_env

        # 3) Fractura y erosión orgánica que rompe el tajo conforme avanza t.
        n_coarse = fbm_erode.sample(
            np.mod(a_norm * np.float32(1.4) - np.float32(0.35 * t), np.float32(1.0)),
            np.mod(r * np.float32(1.6) - np.float32(0.45 * t), np.float32(1.0)),
            t,
        )
        n_detail = fbm_fine.sample(uu, vv, t)
        fracture_field = np.float32(0.65) * n_coarse + np.float32(0.35) * n_detail

        erode_level = np.float32(erosion_strength * (0.04 + 0.82 * (t ** 1.35)))
        erode_mask = _smoothstep(
            float(erode_level - 0.14),
            float(erode_level + 0.18),
            fracture_field + np.float32(0.30) * blade_core,
        )
        blade_fade = np.float32(max(0.08, 1.0 - max(0.0, (t - 0.60) / 0.40) ** 1.3 * 0.92))
        blade_alpha = blade_shape * erode_mask * blade_fade

        # 4) Brasas y chispas que emergen al fracturarse y permanecen al final.
        spark_alpha = np.zeros_like(blade_alpha)
        spark_glow = np.zeros_like(blade_alpha)
        if spark_count > 0 and t > 0.25:
            for i in range(spark_count):
                age = (t - float(spark_birth[i])) / max(1e-3, 1.0 - float(spark_birth[i]))
                if age <= 0.0:
                    continue
                ang_i = float(spark_angles[i]) + float(spark_va[i]) * age
                rad_i = float(spark_r0[i]) + float(spark_vr[i]) * (age ** 0.8)
                sx = rad_i * math.sin(ang_i)
                sy = float(pivot_y) - rad_i * math.cos(ang_i)
                if abs(sx) > 0.88 or abs(sy) > 0.88:
                    continue
                sr = float(spark_size[i]) * (1.15 - 0.55 * age)
                life = math.sin(min(1.0, age) * math.pi * 0.85) * (0.95 - 0.35 * age)
                if life <= 0.01:
                    continue

                # Subventana local para evitar evaluar toda la celda por chispa.
                u_c = (sx + 1.0) * 0.5
                v_c = (sy + 1.0) * 0.5
                rad_px = max(3, int(math.ceil(sr * cell_size * 1.6)))
                px_c = int(round(u_c * (cell_size - 1)))
                py_c = int(round(v_c * (cell_size - 1)))
                x0 = max(0, px_c - rad_px)
                x1 = min(cell_size, px_c + rad_px + 1)
                y0 = max(0, py_c - rad_px)
                y1 = min(cell_size, py_c + rad_px + 1)
                if x0 >= x1 or y0 >= y1:
                    continue

                dist = np.hypot(cx[y0:y1, x0:x1] - np.float32(sx), cy[y0:y1, x0:x1] - np.float32(sy))
                dot = _smoothstep(sr, sr * 0.15, dist) * np.float32(life)
                spark_alpha[y0:y1, x0:x1] = np.maximum(spark_alpha[y0:y1, x0:x1], dot)
                spark_glow[y0:y1, x0:x1] = np.maximum(spark_glow[y0:y1, x0:x1], dot * np.float32(1.2))

        alpha = np.clip(np.maximum(blade_alpha, spark_alpha), np.float32(0.0), np.float32(1.0)) * border_mask
        intensity = np.clip(
            np.float32(0.35) * blade_alpha
            + np.float32(0.85) * blade_core * erode_mask
            + spark_glow,
            np.float32(0.0),
            np.float32(1.0),
        )
        return intensity, alpha

    return _render_sheet(
        size=size,
        grid=grid,
        color_mode=color_mode,
        primary_rgb=primary_rgb,
        secondary_rgb=secondary_rgb,
        frame_renderer=render_frame,
    )


def _pattern_energy_burst(
    params: dict[str, Any],
    *,
    size: int,
    grid: int,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
    seed: int,
) -> Image.Image:
    """Explosión radial con fBm que se expande, forma un anillo hueco y se desintegra."""
    ray_count = _as_int(params, "ray_count", 10)
    turbulence = _as_float(params, "turbulence", 0.45)
    ring_thickness = _as_float(params, "ring_thickness", 0.28)

    if ray_count < 2:
        raise ValueError("'ray_count' debe ser al menos 2.")
    if turbulence < 0:
        raise ValueError("'turbulence' debe ser mayor o igual que 0.")
    if ring_thickness <= 0 or ring_thickness > 0.8:
        raise ValueError("'ring_thickness' debe estar en (0, 0.8].")

    rng = np.random.default_rng(seed)
    fbm_main = _PeriodicFBM3D(rng, base_freq_x=5, base_freq_y=5, base_freq_z=3, octaves=4)
    fbm_rays = _PeriodicFBM3D(rng, base_freq_x=8, base_freq_y=8, base_freq_z=4, octaves=3)
    ray_phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
    ray_phase_b = float(rng.uniform(0.0, 2.0 * math.pi))

    cell_size = size // grid
    lin = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    border_mask = _cell_border_mask(uu, vv)

    cx = np.float32(2.0) * uu - np.float32(1.0)
    cy = np.float32(2.0) * vv - np.float32(1.0)
    r = np.hypot(cx, cy)
    theta = np.arctan2(cy, cx)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Coordenadas angulares continuas sobre el círculo unitario (sin costura en -pi/+pi).
    ang_u = np.float32(0.5) + np.float32(0.35) * cos_t
    ang_v = np.float32(0.5) + np.float32(0.35) * sin_t
    rays_static = (
        np.float32(0.6) * np.sin(np.float32(ray_count) * theta + np.float32(ray_phase_a))
        + np.float32(0.4) * np.cos(np.float32(ray_count * 2 - 1) * theta + np.float32(ray_phase_b))
    )

    def render_frame(_cell: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        # Coordenadas advectadas radialmente hacia afuera conforme progresa la explosión.
        adv_u = np.mod(uu - cos_t * np.float32(0.22 * t), np.float32(1.0))
        adv_v = np.mod(vv - sin_t * np.float32(0.22 * t), np.float32(1.0))
        n_cloud = fbm_main.sample(adv_u, adv_v, t)
        n_streak = fbm_rays.sample(
            np.mod(ang_u + np.float32(0.18) * cos_t * (r - np.float32(0.35 * t)), np.float32(1.0)),
            np.mod(ang_v + np.float32(0.18) * sin_t * (r - np.float32(0.35 * t)), np.float32(1.0)),
            t,
        )

        # Radio exterior en expansión rápida y cavidad interior que ahueca el centro.
        outer_r = 0.30 + 0.56 * (t ** 0.62)
        hollow_progress = max(0.0, (t - 0.16) / 0.84)
        inner_r = (hollow_progress ** 1.10) * max(0.12, outer_r - ring_thickness * (1.0 - 0.35 * t))

        radial_rays = (np.float32(0.5) + np.float32(0.5) * rays_static) * n_streak
        turb_offset = (n_cloud - np.float32(0.5)) * np.float32(turbulence * (0.34 + 0.28 * t))
        r_distorted = r + turb_offset - radial_rays * np.float32(0.16 * (1.0 - 0.3 * t))

        outer_mask = _smoothstep(outer_r + 0.11, outer_r - 0.14, r_distorted)
        if inner_r > 0.005:
            inner_mask = _smoothstep(inner_r - 0.07, inner_r + 0.14, r + turb_offset * np.float32(0.85))
        else:
            inner_mask = np.ones_like(outer_mask)

        shell = outer_mask * inner_mask

        # Desintegración progresiva del anillo externo en la segunda mitad.
        disintegrate = max(0.0, (t - 0.45) / 0.55)
        erode_thresh = 0.08 + 0.66 * (disintegrate ** 1.15)
        wisp_field = np.float32(0.62) * n_cloud + np.float32(0.38) * n_streak
        erode_mask = _smoothstep(erode_thresh - 0.14, erode_thresh + 0.20, wisp_field)

        # Destello sólido inicial en el centro que se apaga al formarse la cavidad.
        flash_weight = max(0.0, 1.0 - t * 2.8)
        core_flash = _smoothstep(0.34, 0.0, r) * np.float32(flash_weight)

        overall_fade = np.float32(1.0 - 0.62 * (disintegrate ** 1.25))
        alpha = np.clip(
            np.maximum(shell * erode_mask * overall_fade, core_flash),
            np.float32(0.0),
            np.float32(1.0),
        ) * border_mask

        # Luminancia intensa en el núcleo inicial y luego en la cresta de la onda expansiva.
        ring_center = 0.5 * (inner_r + outer_r)
        ring_ridge = np.exp(-np.square((r_distorted - np.float32(ring_center)) / np.float32(max(0.08, ring_thickness * 0.55))))
        intensity = np.clip(
            np.float32(0.30) * wisp_field * shell
            + np.float32(0.75) * ring_ridge * shell * erode_mask
            + core_flash * np.float32(1.2),
            np.float32(0.0),
            np.float32(1.0),
        )
        return intensity, alpha

    return _render_sheet(
        size=size,
        grid=grid,
        color_mode=color_mode,
        primary_rgb=primary_rgb,
        secondary_rgb=secondary_rgb,
        frame_renderer=render_frame,
    )


def _build_crack_skeleton(
    rng: np.random.Generator,
    *,
    branch_count: int,
) -> list[tuple[float, float, float, float, float, float, float]]:
    """Genera segmentos ramificados `(x0, y0, x1, y1, birth_t, tip_t, width_scale)` desde el centro."""
    segments: list[tuple[float, float, float, float, float, float, float]] = []
    max_radius = 0.80

    def grow_branch(
        start_x: float,
        start_y: float,
        angle: float,
        steps: int,
        step_len: float,
        start_dist: float,
        width_scale: float,
        depth: int,
    ) -> None:
        x, y = start_x, start_y
        cur_angle = angle
        cur_dist = start_dist

        for step in range(steps):
            cur_angle += float(rng.uniform(-0.42, 0.42))
            seg_len = step_len * float(rng.uniform(0.78, 1.24))
            nx = x + math.cos(cur_angle) * seg_len
            ny = y + math.sin(cur_angle) * seg_len

            # Mantiene las grietas dentro del margen seguro de la celda.
            rad = math.hypot(nx, ny)
            if rad > max_radius:
                scale = max_radius / rad
                nx *= scale
                ny *= scale
                seg_len = math.hypot(nx - x, ny - y)
                if seg_len < 1e-4:
                    break

            next_dist = cur_dist + seg_len
            taper = width_scale * max(0.30, 1.0 - 0.58 * (step / max(1, steps)))
            segments.append((x, y, nx, ny, cur_dist, next_dist, taper))

            # Bifurcaciones secundarias y terciarias en nodos intermedios.
            if depth < 2 and 1 <= step <= steps - 2:
                fork_prob = 0.82 if depth == 0 else 0.45
                if float(rng.random()) < fork_prob:
                    side = -1.0 if float(rng.random()) < 0.5 else 1.0
                    fork_angle = cur_angle + side * float(rng.uniform(0.45, 0.98))
                    grow_branch(
                        nx,
                        ny,
                        fork_angle,
                        steps=max(2, steps - step - 1),
                        step_len=step_len * 0.78,
                        start_dist=next_dist,
                        width_scale=taper * 0.68,
                        depth=depth + 1,
                    )

            x, y = nx, ny
            cur_dist = next_dist

    base_step = 2.0 * math.pi / branch_count
    for idx in range(branch_count):
        ang = idx * base_step + float(rng.uniform(-0.28, 0.28)) * base_step
        grow_branch(
            0.0,
            0.0,
            ang,
            steps=6,
            step_len=0.135,
            start_dist=0.0,
            width_scale=1.0,
            depth=0,
        )

    # Normaliza tiempos de nacimiento/llegada al rango [0, 1].
    max_path = max((seg[5] for seg in segments), default=1.0)
    inv_max = 1.0 / max(max_path, 1e-5)
    return [
        (x0, y0, x1, y1, d0 * inv_max, d1 * inv_max, w_s)
        for (x0, y0, x1, y1, d0, d1, w_s) in segments
    ]


def _pattern_crack_spread(
    params: dict[str, Any],
    *,
    size: int,
    grid: int,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
    seed: int,
) -> Image.Image:
    """Grietas ramificadas que nacen del centro, se extienden, brillan en el clímax y se desvanecen."""
    branch_count = _as_int(params, "branch_count", 7)
    crack_width = _as_float(params, "crack_width", 0.032)
    glow_intensity = _as_float(params, "glow_intensity", 0.85)

    if branch_count < 3:
        raise ValueError("'branch_count' debe ser al menos 3.")
    if crack_width <= 0 or crack_width > 0.2:
        raise ValueError("'crack_width' debe estar en (0, 0.2].")
    if glow_intensity < 0:
        raise ValueError("'glow_intensity' debe ser mayor o igual que 0.")

    rng = np.random.default_rng(seed)
    segments = _build_crack_skeleton(rng, branch_count=branch_count)
    fbm_fade = _PeriodicFBM3D(rng, base_freq_x=6, base_freq_y=6, base_freq_z=3, octaves=3)

    cell_size = size // grid
    lin = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    border_mask = _cell_border_mask(uu, vv)

    cx = np.float32(2.0) * uu - np.float32(1.0)
    cy = np.float32(2.0) * vv - np.float32(1.0)
    r_center = np.hypot(cx, cy)

    def render_frame(_cell: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        # Propagación progresiva desde el centro (0.20 en t=0 hasta 1.0 en t~0.58).
        front = min(1.0, 0.20 + 0.86 * ((min(1.0, t / 0.58)) ** 0.88))

        # Ensanchamiento y pico luminoso en el clímax (t ~ 0.58), luego contracción suave.
        climax = math.exp(-((t - 0.58) / 0.28) ** 2)
        width_mult = 0.65 + 0.78 * climax - 0.25 * max(0.0, (t - 0.68) / 0.32)
        glow_mult = glow_intensity * (0.40 + 0.90 * climax)

        crack_core = np.zeros((cell_size, cell_size), dtype=np.float32)
        crack_glow = np.zeros((cell_size, cell_size), dtype=np.float32)

        for x0, y0, x1, y1, birth_t, tip_t, w_scale in segments:
            if birth_t >= front:
                continue
            seg_prog = 1.0 if tip_t <= front else (front - birth_t) / max(1e-5, tip_t - birth_t)
            ex = x0 + (x1 - x0) * seg_prog
            ey = y0 + (y1 - y0) * seg_prog

            # Afila la punta conforme crece.
            local_w = crack_width * w_scale * width_mult * (0.55 + 0.45 * seg_prog)
            halo_r = local_w * 3.4

            # Recorta por bounding box del segmento en píxeles de la celda.
            min_x = min(x0, ex) - halo_r
            max_x = max(x0, ex) + halo_r
            min_y = min(y0, ey) - halo_r
            max_y = max(y0, ey) + halo_r

            ix0 = max(0, int(math.floor((min_x + 1.0) * 0.5 * (cell_size - 1))))
            ix1 = min(cell_size, int(math.ceil((max_x + 1.0) * 0.5 * (cell_size - 1))) + 1)
            iy0 = max(0, int(math.floor((min_y + 1.0) * 0.5 * (cell_size - 1))))
            iy1 = min(cell_size, int(math.ceil((max_y + 1.0) * 0.5 * (cell_size - 1))) + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            px = cx[iy0:iy1, ix0:ix1]
            py = cy[iy0:iy1, ix0:ix1]
            abx = np.float32(ex - x0)
            aby = np.float32(ey - y0)
            ab_len_sq = float(abx * abx + aby * aby)
            if ab_len_sq < 1e-10:
                continue

            apx = px - np.float32(x0)
            apy = py - np.float32(y0)
            proj = np.clip((apx * abx + apy * aby) / np.float32(ab_len_sq), np.float32(0.0), np.float32(1.0))
            dist = np.hypot(apx - proj * abx, apy - proj * aby)

            # Grosor ligeramente menor hacia el extremo del segmento.
            seg_w = np.float32(local_w) * (np.float32(1.0) - np.float32(0.32) * proj)
            norm_d = dist / np.maximum(seg_w, np.float32(1e-4))

            core = _smoothstep(1.15, 0.25, norm_d)
            halo = np.exp(-norm_d * np.float32(0.85)) * np.float32(min(1.0, glow_mult))

            crack_core[iy0:iy1, ix0:ix1] = np.maximum(crack_core[iy0:iy1, ix0:ix1], core)
            crack_glow[iy0:iy1, ix0:ix1] = np.maximum(crack_glow[iy0:iy1, ix0:ix1], halo)

        # Punto de impacto central brillante en nacimiento y clímax, apagándose hacia el final.
        impact_r = 0.11 + 0.08 * climax
        center_fade = max(0.0, 1.0 - max(0.0, (t - 0.58) / 0.35))
        center_glow = _smoothstep(impact_r * 2.2, 0.0, r_center) * np.float32((0.65 + 0.35 * climax) * center_fade)

        # Desvanecimiento irregular al final de la animación (t > 0.65): el núcleo se enfría y quedan vetas exteriores.
        fade_t = max(0.0, (t - 0.65) / 0.35)
        n_erode = fbm_fade.sample(uu, vv, t)
        if fade_t > 0.0:
            fade_cut = 0.05 + 0.56 * (fade_t ** 1.1)
            erode_mask = _smoothstep(
                fade_cut - 0.16,
                fade_cut + 0.22,
                n_erode + np.float32(0.28) * r_center,
            )
            global_fade = np.float32(1.0 - 0.58 * (fade_t ** 1.15))
        else:
            erode_mask = np.ones_like(crack_core)
            global_fade = np.float32(1.0)

        raw_alpha = np.maximum(crack_core, np.maximum(crack_glow * np.float32(0.68), center_glow * np.float32(0.75)))
        alpha = np.clip(raw_alpha * erode_mask * global_fade, np.float32(0.0), np.float32(1.0)) * border_mask

        intensity = np.clip(
            np.float32(0.95) * crack_core
            + np.float32(0.55) * crack_glow
            + np.float32(0.85) * center_glow,
            np.float32(0.0),
            np.float32(1.0),
        )
        return intensity, alpha

    return _render_sheet(
        size=size,
        grid=grid,
        color_mode=color_mode,
        primary_rgb=primary_rgb,
        secondary_rgb=secondary_rgb,
        frame_renderer=render_frame,
    )


def _pattern_wispy_trail(
    params: dict[str, Any],
    *,
    size: int,
    grid: int,
    color_mode: str,
    primary_rgb: np.ndarray,
    secondary_rgb: np.ndarray,
    seed: int,
) -> Image.Image:
    """Estela vaporosa horizontal: sin costuras en X si `grid=1`, animada por celda si `grid>1`."""
    waves = _as_int(params, "waves", 3)
    turbulence = _as_float(params, "turbulence", 0.50)
    thickness = _as_float(params, "thickness", 0.42)

    if waves < 1:
        raise ValueError("'waves' debe ser al menos 1.")
    if turbulence < 0:
        raise ValueError("'turbulence' debe ser mayor o igual que 0.")
    if thickness <= 0 or thickness > 0.85:
        raise ValueError("'thickness' debe estar en (0, 0.85].")

    rng = np.random.default_rng(seed)
    # Ruido anisotrópico estirado en X para filamentos vaporosos horizontales de Beam/Trail.
    fbm_warp = _PeriodicFBM3D(rng, base_freq_x=max(2, waves), base_freq_y=4, base_freq_z=3, octaves=3)
    fbm_body = _PeriodicFBM3D(rng, base_freq_x=max(3, waves), base_freq_y=8, base_freq_z=4, octaves=4)
    fbm_fine = _PeriodicFBM3D(rng, base_freq_x=max(4, waves * 2), base_freq_y=14, base_freq_z=4, octaves=3)

    phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase3 = float(rng.uniform(0.0, 2.0 * math.pi))

    tileable_x = grid == 1
    cell_size = size // grid
    if tileable_x:
        # Muestreo periódico exacto [0, 1) para costura horizontal perfecta en Beam/Trail.
        u_1d = np.arange(cell_size, dtype=np.float32) / np.float32(cell_size)
    else:
        u_1d = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    v_1d = np.linspace(0.0, 1.0, cell_size, dtype=np.float32)
    uu, vv = np.meshgrid(u_1d, v_1d)

    y_edge_dist = np.minimum(vv, np.float32(1.0) - vv)
    y_border_mask = _smoothstep(0.04, 0.18, y_edge_dist)
    full_border_mask = _cell_border_mask(uu, vv)

    two_pi = np.float32(2.0 * math.pi)

    def render_frame(_cell: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        scroll = float(t) if not tileable_x else 0.0
        phase_anim = np.float32(2.0 * math.pi * scroll)

        # Deformación de dominio periódica en X para ondas orgánicas retorcidas.
        n_warp = fbm_warp.sample(np.mod(uu - np.float32(0.5 * scroll), np.float32(1.0)), vv, t)
        warp_y = (n_warp - np.float32(0.5)) * np.float32(0.28 * turbulence)
        warp_x = (n_warp - np.float32(0.5)) * np.float32(0.18 * turbulence)

        n_body = fbm_body.sample(
            np.mod(uu + warp_x - np.float32(0.9 * scroll), np.float32(1.0)),
            np.clip(vv + warp_y, np.float32(0.0), np.float32(1.0)),
            t,
        )
        n_fine = fbm_fine.sample(
            np.mod(uu - np.float32(1.4 * scroll), np.float32(1.0)),
            np.clip(vv + warp_y * np.float32(1.2), np.float32(0.0), np.float32(1.0)),
            t,
        )

        # Dos filamentos entrelazados con frecuencias enteras (100% periódicos en X).
        w1 = np.sin(two_pi * np.float32(waves) * uu + np.float32(phase1) - phase_anim)
        w2 = np.sin(two_pi * np.float32(waves * 2) * uu + np.float32(phase2) + np.float32(1.5) * phase_anim)
        width_mod = np.float32(0.60) + np.float32(0.52) * n_body + np.float32(0.16) * np.cos(
            two_pi * np.float32(waves) * uu + np.float32(phase3) - phase_anim
        )

        center_a = np.float32(0.5) + np.float32(0.065) * w1 + np.float32(0.028) * w2 + warp_y * np.float32(0.55)
        center_b = np.float32(0.5) - np.float32(0.055) * w1 + np.float32(0.032) * w2 - warp_y * np.float32(0.45)

        half_w = np.maximum(np.float32(0.05), np.float32(thickness * 0.5) * width_mod)
        dy_a = np.abs(vv - center_a) / half_w
        dy_b = np.abs(vv - center_b) / (half_w * np.float32(0.68))

        # Bordes vaporosos esculpidos por ruido estirado horizontalmente (evita aspecto rectangular).
        wisp_carve = (np.float32(0.54) - n_fine) * np.float32(1.05 * turbulence)
        ribbon_a = _smoothstep(1.22, 0.10, dy_a + wisp_carve)
        ribbon_b = _smoothstep(1.15, 0.16, dy_b - wisp_carve * np.float32(0.8)) * np.float32(0.72)
        core_filament = _smoothstep(0.42, 0.0, dy_a) * (np.float32(0.50) + np.float32(0.50) * n_fine)

        combined = np.maximum(ribbon_a, ribbon_b) * (np.float32(0.38) + np.float32(0.85) * n_body)

        if tileable_x:
            alpha = np.clip(combined, np.float32(0.0), np.float32(1.0)) * y_border_mask
            intensity = np.clip(
                np.float32(0.42) * combined + np.float32(0.80) * core_filament,
                np.float32(0.0),
                np.float32(1.0),
            )
            return intensity, alpha

        # Modo flipbook (grid > 1): el trazo avanza, se ensancha con turbulencia y se disipa en volutas.
        head = min(1.0, 0.36 + 1.45 * t)
        tail = max(0.0, (t - 0.22) * 0.68)
        x_env = _smoothstep(head + 0.06, head - 0.14, uu) * _smoothstep(tail - 0.06, tail + 0.22, uu)

        disperse = max(0.0, (t - 0.48) / 0.52)
        erode_cut = 0.05 + 0.52 * (disperse ** 1.15)
        erode_mask = _smoothstep(erode_cut - 0.14, erode_cut + 0.22, np.float32(0.55) * n_body + np.float32(0.45) * n_fine)
        fade = np.float32(1.0 - 0.60 * (disperse ** 1.2))

        alpha = np.clip(combined * x_env * erode_mask * fade, np.float32(0.0), np.float32(1.0)) * full_border_mask
        intensity = np.clip(
            (np.float32(0.40) * combined + np.float32(0.85) * core_filament) * x_env * erode_mask,
            np.float32(0.0),
            np.float32(1.0),
        )
        return intensity, alpha

    return _render_sheet(
        size=size,
        grid=grid,
        color_mode=color_mode,
        primary_rgb=primary_rgb,
        secondary_rgb=secondary_rgb,
        frame_renderer=render_frame,
    )


PATTERN_GENERATORS: dict[str, Callable[..., Image.Image]] = {
    "evolving_slash": _pattern_evolving_slash,
    "energy_burst": _pattern_energy_burst,
    "crack_spread": _pattern_crack_spread,
    "wispy_trail": _pattern_wispy_trail,
}


def build_texture(params: dict[str, Any]) -> Image.Image:
    """Construye y devuelve la imagen PIL ``RGBA`` para ``params["pattern"]``."""
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    pattern = params.get("pattern")
    if not isinstance(pattern, str) or pattern not in PATTERN_GENERATORS:
        available = ", ".join(sorted(PATTERN_GENERATORS))
        raise ValueError(
            f"Patrón de textura inválido o faltante: {pattern!r}. "
            f"Valores soportados en params['pattern']: {available}."
        )

    size = _as_int(params, "size", DEFAULT_SIZE)
    default_grid = 1 if pattern == "wispy_trail" else 4
    grid = _parse_grid(params, default=default_grid)
    if size <= 0 or size % grid != 0:
        raise ValueError(
            f"El parámetro 'size' ({size}) debe ser positivo y divisible por 'grid' ({grid})."
        )

    color_mode = params.get("color_mode", "tintable")
    if not isinstance(color_mode, str) or color_mode not in VALID_COLOR_MODES:
        valid = ", ".join(VALID_COLOR_MODES)
        raise ValueError(f"El parámetro 'color_mode' debe ser uno de: {valid}.")

    primary_rgb = _parse_color(params.get("primary_color", DEFAULT_PRIMARY_COLOR), "primary_color")
    secondary_rgb = _parse_color(params.get("secondary_color", DEFAULT_SECONDARY_COLOR), "secondary_color")
    seed = _as_int(params, "seed", 42)

    return PATTERN_GENERATORS[pattern](
        params,
        size=size,
        grid=grid,
        color_mode=color_mode,
        primary_rgb=primary_rgb,
        secondary_rgb=secondary_rgb,
        seed=seed,
    )


def generate(params: dict[str, Any], output_path: Path | str) -> Path:
    """Punto de entrada estándar invocado por ``vfxcli bake``.

    Lee ``params["pattern"]`` para despachar al generador correspondiente y guarda
    un PNG en modo ``RGBA`` en ``output_path``.
    """
    image = build_texture(params)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")
    return target
