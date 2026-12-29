"""Generador de flipbooks volumétricos y texturas PBR (`.png` RGBA) en Blender Cycles GPU."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Optional

from vfxcli.generators.blender_meshes import (
    BLENDER_SCRIPTS_DIR,
    BlenderExecutionError,
    BlenderMeshError,
    BlenderNotFoundError,
    _summarize_output,
    resolve_blender_executable,
)
from vfxcli.remote import (
    PNG_PREFIX,
    bake_remote,
    is_remote_configured,
)

VOLUMETRIC_SCRIPT_NAME = "volumetric_flipbook.py"
VALID_PATTERNS = ("abyss_smoke", "energy_vortex", "ground_fissure_pbr")
VALID_GRIDS = (4, 8)
VALID_COLOR_MODES = ("colored", "tintable")
DEFAULT_SIZE = 1024
DEFAULT_GRID = 4
DEFAULT_SAMPLES = 24
DEFAULT_TIMEOUT_SECONDS = 300.0


class BlenderTextureError(BlenderMeshError):
    """Error base para fallos al renderizar flipbooks volumétricos con Blender Cycles."""


def _parse_int(params: dict[str, Any], key: str, default: int) -> int:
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


def _parse_grid(params: dict[str, Any], default: int = DEFAULT_GRID) -> int:
    raw = params.get("grid", default)
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or raw[0] != raw[1]:
            raise ValueError(
                f"El parámetro 'grid' debe ser 4 u 8 (o par cuadrado [4, 4]/[8, 8]); recibido: {raw!r}."
            )
        raw = raw[0]
    grid = _parse_int({"grid": raw}, "grid", default)
    if grid not in VALID_GRIDS:
        valid = ", ".join(str(g) for g in VALID_GRIDS)
        raise ValueError(f"El parámetro 'grid' debe ser uno de {{{valid}}} (recibido: {grid}).")
    return grid


def validate_params(params: dict[str, Any]) -> dict[str, Any]:
    """Valida y normaliza los parámetros de `blender_textures`."""
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    pattern = params.get("pattern")
    if not isinstance(pattern, str) or pattern not in VALID_PATTERNS:
        available = ", ".join(VALID_PATTERNS)
        raise ValueError(
            f"Patrón volumétrico inválido o faltante en params['pattern']: {pattern!r}. "
            f"Valores soportados: {available}."
        )

    grid = _parse_grid(params, default=DEFAULT_GRID)
    size = _parse_int(params, "size", DEFAULT_SIZE)
    if size <= 0 or size % grid != 0:
        raise ValueError(
            f"El parámetro 'size' ({size}) debe ser positivo y divisible por 'grid' ({grid})."
        )

    samples = _parse_int(params, "samples", DEFAULT_SAMPLES)
    if samples < 1 or samples > 512:
        raise ValueError(f"El parámetro 'samples' debe estar entre 1 y 512 (recibido: {samples}).")

    seed = _parse_int(params, "seed", 42)

    color_mode = params.get("color_mode", "colored")
    if not isinstance(color_mode, str) or color_mode not in VALID_COLOR_MODES:
        valid = ", ".join(VALID_COLOR_MODES)
        raise ValueError(f"El parámetro 'color_mode' debe ser uno de: {valid}.")

    return {
        **params,
        "pattern": pattern,
        "grid": grid,
        "size": size,
        "samples": samples,
        "seed": seed,
        "color_mode": color_mode,
    }


def resolve_volumetric_script() -> Path:
    """Devuelve la ruta verificada a `volumetric_flipbook.py`."""
    script_path = BLENDER_SCRIPTS_DIR / VOLUMETRIC_SCRIPT_NAME
    if not script_path.is_file():
        raise BlenderTextureError(
            f"No se encontró el script volumétrico de Blender esperado: '{script_path}'."
        )
    return script_path


def generate(
    params: dict[str, Any],
    output_path: Path | str,
    *,
    timeout: Optional[float] = None,
    remote: bool = False,
    allow_remote_fallback: bool = True,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Path:
    """Genera un flipbook volumétrico PNG RGBA mediante Blender Cycles (local o GPU remota).

    - Si `remote=True`, delega directamente a `POST /bake/blender_textures` vía `vfxcli.remote.bake_remote`.
    - Si `remote=False` y falta Blender local, hace fallback automático al GPU Worker cuando
      `allow_remote_fallback=True` y `VFXCLI_GPU_URL` está configurado.
    """
    normalized = validate_params(params)
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if remote:
        return bake_remote("blender_textures", normalized, target, env=env, env_file=env_file)

    try:
        blender_bin = resolve_blender_executable(env=env, env_file=env_file)
    except BlenderNotFoundError:
        if allow_remote_fallback and is_remote_configured(env=env, env_file=env_file):
            return bake_remote("blender_textures", normalized, target, env=env, env_file=env_file)
        raise

    script_path = resolve_volumetric_script()
    effective_timeout = (
        float(timeout)
        if timeout is not None
        else float(normalized.get("timeout", DEFAULT_TIMEOUT_SECONDS))
    )
    if effective_timeout <= 0:
        raise ValueError("El parámetro 'timeout' debe ser mayor que 0.")

    payload = {
        "pattern": normalized["pattern"],
        "output_path": str(target),
        "params": normalized,
    }

    with tempfile.TemporaryDirectory(prefix="vfxcli_blender_tex_") as tmp_dir:
        config_path = Path(tmp_dir) / "config.json"
        config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        cmd = [
            blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            str(config_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BlenderExecutionError(
                f"Blender Cycles superó el tiempo límite ({effective_timeout:.1f}s) ejecutando "
                f"'{script_path.name}' para '{target.name}'."
            ) from exc
        except OSError as exc:
            raise BlenderExecutionError(
                f"No se pudo iniciar el ejecutable de Blender '{blender_bin}': {exc}"
            ) from exc

    if proc.returncode != 0:
        detail = _summarize_output(proc.stderr, proc.stdout)
        raise BlenderExecutionError(
            f"Blender Cycles finalizó con código {proc.returncode} al ejecutar '{script_path.name}':\n{detail}"
        )

    if not target.is_file() or target.stat().st_size < 8:
        detail = _summarize_output(proc.stderr, proc.stdout)
        raise BlenderExecutionError(
            f"Blender Cycles terminó con código 0 pero no generó un PNG válido en '{target}'.\nSalida:\n{detail}"
        )

    header = target.read_bytes()[:8]
    if not header.startswith(PNG_PREFIX):
        raise BlenderExecutionError(
            f"El archivo generado por Blender en '{target}' no posee cabecera PNG válida."
        )

    return target
