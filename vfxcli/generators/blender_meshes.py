"""Generador de mallas orgánicas complejas (.glb) ejecutando Blender 4.x en modo headless."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Optional

BLENDER_SCRIPTS_DIR = Path(__file__).resolve().parent / "blender_scripts"
DEFAULT_TIMEOUT_SECONDS = 180.0

SHAPE_SCRIPTS: dict[str, str] = {
    "organic_tendrils": "organic_tendrils.py",
    "sculpted_spike_cluster": "sculpted_spike_cluster.py",
    "cloth_ribbon": "cloth_ribbon.py",
    "victorian_briefcase": "victorian_briefcase.py",
    "puppet_crossbar": "puppet_crossbar.py",
}


class BlenderMeshError(RuntimeError):
    """Error base para fallos al generar mallas con Blender headless."""


class BlenderNotFoundError(BlenderMeshError):
    """Se lanza cuando no se encuentra el ejecutable de Blender local."""


class BlenderExecutionError(BlenderMeshError):
    """Se lanza cuando el proceso headless de Blender falla, expira o no genera `.glb`."""


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Lee pares `KEY=VALUE` de un archivo `.env` local sin dependencias externas."""
    if not path.is_file():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def resolve_blender_executable(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> str:
    """Resuelve el ejecutable de Blender buscando primero `BLENDER_PATH` (env/`.env`) y luego `PATH`."""
    merged: dict[str, str] = {}
    dotenv_path = Path(env_file) if env_file is not None else Path.cwd() / ".env"
    merged.update(_parse_dotenv(dotenv_path))
    merged.update(dict(os.environ if env is None else env))

    configured = merged.get("BLENDER_PATH", "").strip()
    if configured:
        candidate = Path(configured)
        if candidate.is_file():
            return str(candidate)
        resolved = shutil.which(configured)
        if resolved:
            return resolved
        raise BlenderNotFoundError(
            f"La ruta configurada en BLENDER_PATH no existe o no es ejecutable: '{configured}'. "
            "Verifica la ruta a Blender 4.x en tu variable de entorno/archivo `.env`, "
            "añade `blender` al PATH o ejecuta el bake en un entorno remoto con Blender instalado."
        )

    from_path = shutil.which("blender")
    if from_path:
        return from_path

    raise BlenderNotFoundError(
        "No se encontró el ejecutable de Blender (ni en `BLENDER_PATH` ni en el `PATH` del sistema). "
        "Instala Blender 4.x y define `BLENDER_PATH` en tu entorno o en `.env` "
        "(ej. BLENDER_PATH=\"C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe\"), "
        "o delega el bake a una máquina/contenedor remoto con Blender."
    )


def resolve_shape_script(shape: Any) -> Path:
    """Valida `params['shape']` y devuelve la ruta al script `bpy` correspondiente."""
    if not isinstance(shape, str) or shape not in SHAPE_SCRIPTS:
        available = ", ".join(sorted(SHAPE_SCRIPTS))
        raise ValueError(
            f"Forma orgánica inválida o faltante en params['shape']: {shape!r}. "
            f"Valores soportados: {available}."
        )
    script_path = BLENDER_SCRIPTS_DIR / SHAPE_SCRIPTS[shape]
    if not script_path.is_file():
        raise BlenderMeshError(f"No se encontró el script de Blender esperado: '{script_path}'.")
    return script_path


def _summarize_output(stderr: Optional[str], stdout: Optional[str], max_chars: int = 1200) -> str:
    text = (stderr or "").strip()
    if not text:
        text = (stdout or "").strip()
    if not text:
        return "(sin salida de error de Blender)"
    if len(text) > max_chars:
        return "...\n" + text[-max_chars:]
    return text


def generate(
    params: dict[str, Any],
    output_path: Path | str,
    *,
    timeout: Optional[float] = None,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Path:
    """Punto de entrada estándar invocado por `vfxcli bake` para mallas orgánicas en Blender.

    Lee `params["shape"]`, serializa `params` + `output_path` en un JSON temporal,
    invoca Blender en modo headless (`--background --factory-startup --python ...`)
    y verifica que el archivo `.glb` resultante exista y no esté vacío.
    """
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    script_path = resolve_shape_script(params.get("shape"))
    blender_bin = resolve_blender_executable(env=env, env_file=env_file)

    effective_timeout = (
        float(timeout)
        if timeout is not None
        else float(params.get("timeout", DEFAULT_TIMEOUT_SECONDS))
    )
    if effective_timeout <= 0:
        raise ValueError("El parámetro 'timeout' debe ser mayor que 0.")

    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "shape": params["shape"],
        "output_path": str(target),
        "params": dict(params),
    }

    with tempfile.TemporaryDirectory(prefix="vfxcli_blender_") as tmp_dir:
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
                f"Blender superó el tiempo límite ({effective_timeout:.1f}s) ejecutando "
                f"'{script_path.name}' para '{target.name}'."
            ) from exc
        except OSError as exc:
            raise BlenderExecutionError(
                f"No se pudo iniciar el ejecutable de Blender '{blender_bin}': {exc}"
            ) from exc

    if proc.returncode != 0:
        detail = _summarize_output(proc.stderr, proc.stdout)
        raise BlenderExecutionError(
            f"Blender finalizó con código {proc.returncode} al ejecutar '{script_path.name}':\n{detail}"
        )

    if not target.is_file() or target.stat().st_size == 0:
        detail = _summarize_output(proc.stderr, proc.stdout)
        raise BlenderExecutionError(
            f"Blender terminó con código 0 pero no generó un archivo válido en '{target}' "
            f"(ausente o vacío).\nSalida:\n{detail}"
        )

    return target
