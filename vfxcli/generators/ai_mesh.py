"""Generador de esculturas orgánicas 3D complejas (`.glb`) mediante GPU Worker o APIs AI 3D."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Optional

import requests

from vfxcli.generators.blender_meshes import (
    BLENDER_SCRIPTS_DIR,
    BlenderNotFoundError,
    resolve_blender_executable,
)
from vfxcli.remote import (
    RemoteConfig,
    bake_remote,
    load_env_values,
    load_remote_config,
    validate_glb_bytes,
)

VALID_PROVIDERS = ("remote", "tripo", "meshy")
VALID_PIVOTS = ("bottom", "center")
DEFAULT_MAX_TRIANGLES = 8000
ROBLOX_HARD_TRIANGLE_LIMIT = 9999
DEFAULT_POLL_TIMEOUT = 300.0
DEFAULT_POLL_INTERVAL = 2.0
DEFAULT_REQUEST_TIMEOUT = 60.0

TRIPO_TASK_URL = "https://api.tripo3d.ai/v2/openapi/task"
MESHY_TEXT_TO_3D_URL = "https://api.meshy.ai/openapi/v2/text-to-3d"


class AIMeshError(RuntimeError):
    """Error base para la generación de mallas orgánicas mediante `ai_mesh`."""


class AIMeshConfigError(AIMeshError):
    """Se lanza cuando faltan `VFXCLI_GPU_URL` y las credenciales de proveedor AI 3D."""


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("El parámetro obligatorio 'prompt' debe ser un texto no vacío.")

    raw_max_tris = params.get("max_triangles", DEFAULT_MAX_TRIANGLES)
    if isinstance(raw_max_tris, bool):
        raise ValueError("El parámetro 'max_triangles' debe ser un entero.")
    try:
        max_triangles = int(raw_max_tris)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El parámetro 'max_triangles' debe ser un entero (recibido: {raw_max_tris!r}).") from exc
    if not (64 <= max_triangles <= ROBLOX_HARD_TRIANGLE_LIMIT):
        raise ValueError(
            f"'max_triangles' debe estar entre 64 y {ROBLOX_HARD_TRIANGLE_LIMIT} (recibido: {max_triangles})."
        )

    pivot = params.get("pivot", "bottom")
    if not isinstance(pivot, str) or pivot not in VALID_PIVOTS:
        valid = ", ".join(VALID_PIVOTS)
        raise ValueError(f"El parámetro 'pivot' debe ser uno de: {valid}.")

    raw_seed = params.get("seed", 42)
    if isinstance(raw_seed, bool):
        raise ValueError("El parámetro 'seed' debe ser un entero.")
    try:
        seed = int(raw_seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El parámetro 'seed' debe ser un entero (recibido: {raw_seed!r}).") from exc

    provider = str(params.get("provider", "remote")).strip().lower() or "remote"
    if provider not in VALID_PROVIDERS:
        valid = ", ".join(VALID_PROVIDERS)
        raise ValueError(f"Proveedor AI Mesh inválido: {provider!r}. Valores soportados: {valid}.")

    raw_target_size = params.get("target_size_studs")
    target_size_studs: Optional[float] = None
    if raw_target_size is not None:
        if isinstance(raw_target_size, bool):
            raise ValueError("El parámetro 'target_size_studs' debe ser un número positivo.")
        try:
            target_size_studs = float(raw_target_size)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"El parámetro 'target_size_studs' debe ser numérico (recibido: {raw_target_size!r})."
            ) from exc
        if target_size_studs <= 0:
            raise ValueError("'target_size_studs' debe ser mayor que 0.")

    return {
        **params,
        "prompt": prompt.strip(),
        "max_triangles": max_triangles,
        "pivot": pivot,
        "target_size_studs": target_size_studs,
        "seed": seed,
        "provider": provider,
    }


def _optimize_with_local_blender_if_available(
    raw_glb_bytes: bytes,
    output_path: Path,
    *,
    max_triangles: int,
    pivot: str,
    target_size_studs: Optional[float] = None,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Path:
    """Si existe Blender local, pasa el `.glb` descargado por `roblox_optimizer.py`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    optimizer_script = BLENDER_SCRIPTS_DIR / "roblox_optimizer.py"

    try:
        blender_bin = resolve_blender_executable(env=env, env_file=env_file)
    except BlenderNotFoundError:
        output_path.write_bytes(raw_glb_bytes)
        return output_path

    if not optimizer_script.is_file():
        output_path.write_bytes(raw_glb_bytes)
        return output_path

    with tempfile.TemporaryDirectory(prefix="vfxcli_aimodel_") as tmp_dir:
        raw_path = Path(tmp_dir) / "raw_input.glb"
        raw_path.write_bytes(raw_glb_bytes)

        cmd = [
            blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            str(optimizer_script),
            "--",
            str(raw_path),
            str(output_path.resolve()),
            "--max-triangles",
            str(max_triangles),
            "--pivot",
            pivot,
        ]
        if target_size_studs is not None:
            cmd.extend(["--target-size-studs", str(target_size_studs)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180.0,
            check=False,
        )
        if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise AIMeshError(
                f"Falló la optimización local con `roblox_optimizer.py` (código {proc.returncode}): {detail}"
            )
    return output_path


def _download_glb(
    url: str,
    *,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> bytes:
    getter = session.get if session is not None else requests.get
    try:
        resp = getter(url, timeout=timeout)
    except requests.RequestException as exc:
        raise AIMeshError(f"Error descargando modelo .glb desde '{url}': {exc}") from exc
    if not (200 <= resp.status_code < 300):
        raise AIMeshError(f"Error HTTP {resp.status_code} al descargar modelo .glb desde '{url}'.")
    return validate_glb_bytes(resp.content, source=url)


def _generate_with_tripo(
    normalized: dict[str, Any],
    *,
    api_key: str,
    session: Optional[requests.Session] = None,
    poll_timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> bytes:
    headers = {"Authorization": f"Bearer {api_key}"}
    poster = session.post if session is not None else requests.post
    getter = session.get if session is not None else requests.get

    create_payload = {
        "type": "text_to_model",
        "prompt": normalized["prompt"],
        "model_seed": normalized["seed"],
    }
    try:
        resp = poster(TRIPO_TASK_URL, json=create_payload, headers=headers, timeout=DEFAULT_REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise AIMeshError(f"Error conectando con Tripo API: {exc}") from exc
    if not (200 <= resp.status_code < 300):
        raise AIMeshError(f"Tripo API rechazó la tarea (HTTP {resp.status_code}): {resp.text[:300]}")

    body = resp.json()
    task_id = (body.get("data") or {}).get("task_id") if isinstance(body, dict) else None
    if not task_id:
        raise AIMeshError("Tripo API no devolvió `data.task_id`.")

    poll_url = f"{TRIPO_TASK_URL}/{task_id}"
    deadline = clock_fn() + poll_timeout
    delay = max(0.05, poll_interval)

    while True:
        remaining = deadline - clock_fn()
        if remaining <= 0:
            raise AIMeshError(f"Timeout ({poll_timeout:.1f}s) esperando tarea Tripo '{task_id}'.")

        poll_resp = getter(poll_url, headers=headers, timeout=DEFAULT_REQUEST_TIMEOUT)
        if not (200 <= poll_resp.status_code < 300):
            raise AIMeshError(f"Error HTTP {poll_resp.status_code} consultando tarea Tripo '{task_id}'.")
        data = (poll_resp.json() or {}).get("data") or {}
        status = str(data.get("status", "")).lower()

        if status == "success":
            output = data.get("output") or {}
            glb_url = output.get("pbr_model") or output.get("model") or output.get("base_model")
            if not glb_url:
                raise AIMeshError(f"La tarea Tripo '{task_id}' finalizó sin URL de modelo .glb.")
            return _download_glb(glb_url, session=session)

        if status in ("failed", "cancelled", "banned", "expired"):
            raise AIMeshError(f"La tarea Tripo '{task_id}' terminó con estado '{status}'.")

        sleep_fn(min(delay, remaining))
        delay = min(10.0, delay * 1.35)


def _generate_with_meshy(
    normalized: dict[str, Any],
    *,
    api_key: str,
    session: Optional[requests.Session] = None,
    poll_timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> bytes:
    headers = {"Authorization": f"Bearer {api_key}"}
    poster = session.post if session is not None else requests.post
    getter = session.get if session is not None else requests.get

    create_payload = {
        "mode": "preview",
        "prompt": normalized["prompt"],
        "seed": normalized["seed"],
        "target_polycount": normalized["max_triangles"],
    }
    try:
        resp = poster(MESHY_TEXT_TO_3D_URL, json=create_payload, headers=headers, timeout=DEFAULT_REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise AIMeshError(f"Error conectando con Meshy API: {exc}") from exc
    if not (200 <= resp.status_code < 300):
        raise AIMeshError(f"Meshy API rechazó la tarea (HTTP {resp.status_code}): {resp.text[:300]}")

    body = resp.json()
    task_id = body.get("result") if isinstance(body, dict) else None
    if not task_id:
        raise AIMeshError("Meshy API no devolvió `result` (task_id).")

    poll_url = f"{MESHY_TEXT_TO_3D_URL}/{task_id}"
    deadline = clock_fn() + poll_timeout
    delay = max(0.05, poll_interval)

    while True:
        remaining = deadline - clock_fn()
        if remaining <= 0:
            raise AIMeshError(f"Timeout ({poll_timeout:.1f}s) esperando tarea Meshy '{task_id}'.")

        poll_resp = getter(poll_url, headers=headers, timeout=DEFAULT_REQUEST_TIMEOUT)
        if not (200 <= poll_resp.status_code < 300):
            raise AIMeshError(f"Error HTTP {poll_resp.status_code} consultando tarea Meshy '{task_id}'.")
        data = poll_resp.json() or {}
        status = str(data.get("status", "")).upper()

        if status == "SUCCEEDED":
            model_urls = data.get("model_urls") or {}
            glb_url = model_urls.get("glb")
            if not glb_url:
                raise AIMeshError(f"La tarea Meshy '{task_id}' finalizó sin `model_urls.glb`.")
            return _download_glb(glb_url, session=session)

        if status in ("FAILED", "EXPIRED", "CANCELED"):
            raise AIMeshError(f"La tarea Meshy '{task_id}' terminó con estado '{status}'.")

        sleep_fn(min(delay, remaining))
        delay = min(10.0, delay * 1.35)


def generate(
    params: dict[str, Any],
    output_path: Path | str,
    *,
    remote_config: Optional[RemoteConfig] = None,
    session: Optional[requests.Session] = None,
    poll_timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Path:
    """Punto de entrada estándar invocado por `vfxcli bake` para esculturas orgánicas AI 3D.

    - Si `provider == "remote"` (defecto) o `VFXCLI_GPU_URL` está definido y no hay clave
      del proveedor externo, delega a `POST /bake/ai_mesh` en el GPU Worker.
    - Si `provider` es `"tripo"` o `"meshy"` con su API Key configurada, ejecuta el cliente
      HTTP con polling, descarga el `.glb` y lo optimiza con `roblox_optimizer.py` si Blender está disponible.
    """
    normalized = _validate_params(params)
    target = Path(output_path)
    merged_env = load_env_values(env=env, env_file=env_file)
    cfg = remote_config if remote_config is not None else load_remote_config(env=merged_env, env_file=env_file)
    provider = normalized["provider"]

    if provider == "remote":
        if cfg is not None:
            return bake_remote("ai_mesh", normalized, target, config=cfg, session=session)
        raise AIMeshConfigError(
            "No hay GPU Worker remoto (`VFXCLI_GPU_URL`) configurado para `ai_mesh`. "
            "Configura `VFXCLI_GPU_URL` usando Google Colab (`gpu_worker/colab_worker.ipynb`) "
            "o Google Cloud Run, o selecciona `provider: \"tripo\"` / `\"meshy\"` con `TRIPO_API_KEY` / `MESHY_API_KEY` en `.env`."
        )

    if provider == "tripo":
        tripo_key = merged_env.get("TRIPO_API_KEY", "").strip()
        if tripo_key:
            raw_glb = _generate_with_tripo(
                normalized,
                api_key=tripo_key,
                session=session,
                poll_timeout=poll_timeout,
                poll_interval=poll_interval,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            return _optimize_with_local_blender_if_available(
                raw_glb,
                target,
                max_triangles=normalized["max_triangles"],
                pivot=normalized["pivot"],
                target_size_studs=normalized["target_size_studs"],
                env=merged_env,
                env_file=env_file,
            )
        if cfg is not None:
            return bake_remote("ai_mesh", normalized, target, config=cfg, session=session)
        raise AIMeshConfigError(
            "Falta `TRIPO_API_KEY` y tampoco hay `VFXCLI_GPU_URL` configurado. "
            "Configura `TRIPO_API_KEY` en `.env` o levanta el GPU Worker en Colab/Cloud Run con `VFXCLI_GPU_URL`."
        )

    if provider == "meshy":
        meshy_key = merged_env.get("MESHY_API_KEY", "").strip()
        if meshy_key:
            raw_glb = _generate_with_meshy(
                normalized,
                api_key=meshy_key,
                session=session,
                poll_timeout=poll_timeout,
                poll_interval=poll_interval,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            return _optimize_with_local_blender_if_available(
                raw_glb,
                target,
                max_triangles=normalized["max_triangles"],
                pivot=normalized["pivot"],
                target_size_studs=normalized["target_size_studs"],
                env=merged_env,
                env_file=env_file,
            )
        if cfg is not None:
            return bake_remote("ai_mesh", normalized, target, config=cfg, session=session)
        raise AIMeshConfigError(
            "Falta `MESHY_API_KEY` y tampoco hay `VFXCLI_GPU_URL` configurado. "
            "Configura `MESHY_API_KEY` en `.env` o levanta el GPU Worker en Colab/Cloud Run con `VFXCLI_GPU_URL`."
        )

    raise ValueError(f"Proveedor AI Mesh no soportado: {provider!r}.")
