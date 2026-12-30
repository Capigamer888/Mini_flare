"""Cliente HTTP para delegar generación de mallas `.glb` a un servidor GPU remoto (Colab / Cloud Run)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional

import requests

DEFAULT_HEALTH_TIMEOUT = 15.0
DEFAULT_BAKE_TIMEOUT = 300.0
DEFAULT_AI_BAKE_TIMEOUT = 600.0
DEFAULT_POLL_INTERVAL = 3.0
GLB_MAGIC = b"glTF"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PNG_PREFIX = b"\x89PNG"

REMOTE_CAPABLE_GENERATORS = ("blender_meshes", "blender_textures", "ai_mesh")
_GENERATOR_ENDPOINTS: dict[str, str] = {
    "blender_meshes": "blender",
    "blender": "blender",
    "blender_textures": "blender_textures",
    "ai_mesh": "ai_mesh",
}
_PNG_ENDPOINTS = frozenset({"blender_textures"})


class RemoteError(RuntimeError):
    """Error base para operaciones con el GPU Worker remoto de `vfxcli`."""


class RemoteConfigError(RemoteError):
    """Se lanza cuando falta `VFXCLI_GPU_URL` o la configuración remota es inválida."""


class RemoteAuthError(RemoteError):
    """Se lanza cuando el servidor remoto rechaza el token Bearer (HTTP 401/403)."""


class RemoteRequestError(RemoteError):
    """Se lanza ante errores de red, respuestas HTTP de error o `.glb` inválido."""


@dataclass(frozen=True)
class RemoteConfig:
    """Configuración del GPU Worker remoto (`VFXCLI_GPU_URL` y `VFXCLI_GPU_TOKEN` opcional)."""

    base_url: str
    token: Optional[str] = None

    def headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}


def parse_dotenv(path: Path) -> dict[str, str]:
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


def load_env_values(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> dict[str, str]:
    """Combina `.env` local con variables de entorno (dando prioridad al entorno real)."""
    merged: dict[str, str] = {}
    dotenv_path = Path(env_file) if env_file is not None else Path.cwd() / ".env"
    merged.update(parse_dotenv(dotenv_path))
    merged.update(dict(os.environ if env is None else env))
    return merged


def load_remote_config(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Optional[RemoteConfig]:
    """Devuelve `RemoteConfig` si `VFXCLI_GPU_URL` está configurado; en caso contrario `None`."""
    merged = load_env_values(env=env, env_file=env_file)
    raw_url = merged.get("VFXCLI_GPU_URL", "").strip().rstrip("/")
    if not raw_url:
        return None
    if not raw_url.startswith(("http://", "https://")):
        raise RemoteConfigError(
            f"VFXCLI_GPU_URL inválido: {raw_url!r}. Debe comenzar con 'http://' o 'https://'."
        )
    token = merged.get("VFXCLI_GPU_TOKEN", "").strip() or None
    return RemoteConfig(base_url=raw_url, token=token)


def require_remote_config(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> RemoteConfig:
    """Exige que `VFXCLI_GPU_URL` esté configurado y devuelve `RemoteConfig`."""
    cfg = load_remote_config(env=env, env_file=env_file)
    if cfg is None:
        raise RemoteConfigError(
            "Falta la variable de entorno VFXCLI_GPU_URL para ejecutar en GPU remota. "
            "Inicia el worker en Google Colab (`gpu_worker/colab_worker.ipynb`) o Google Cloud Run "
            "y configura `VFXCLI_GPU_URL` (y opcionalmente `VFXCLI_GPU_TOKEN`) en `.env`."
        )
    return cfg


def is_remote_configured(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> bool:
    """Indica si existe una URL de GPU Worker configurada en entorno o `.env`."""
    try:
        return load_remote_config(env=env, env_file=env_file) is not None
    except RemoteConfigError:
        return False


def _extract_error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        text = (getattr(response, "text", "") or "").strip()
        return text[:300] if text else f"HTTP {response.status_code}"

    if isinstance(body, dict):
        for key in ("detail", "message", "error"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return json.dumps(body, ensure_ascii=False)[:300]


def validate_glb_bytes(data: bytes, *, source: str = "servidor remoto") -> bytes:
    """Verifica que los bytes descargados correspondan a un archivo `.glb` válido (`b'glTF'`)."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 12 or not bytes(data).startswith(GLB_MAGIC):
        raise RemoteRequestError(
            f"La respuesta de {source} no es un archivo .glb válido (falta cabecera binaria 'glTF')."
        )
    return bytes(data)


def validate_png_bytes(data: bytes, *, source: str = "servidor remoto") -> bytes:
    """Verifica que los bytes descargados correspondan a una imagen `.png` válida (`b'\\x89PNG'`)."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 8 or not bytes(data).startswith(PNG_PREFIX):
        raise RemoteRequestError(
            f"La respuesta de {source} no es un archivo .png válido (falta cabecera binaria '\\x89PNG')."
        )
    return bytes(data)


def _format_connection_error(url: str, exc: requests.RequestException) -> str:
    msg = str(exc)
    if "NameResolutionError" in msg or "getaddrinfo failed" in msg:
        return (
            f"No se pudo resolver el host del GPU Worker ({url}): {msg}. "
            "Sugerencia: si el túnel de trycloudflare.com acaba de iniciarse, espera 10-15s y ejecuta "
            "`ipconfig /flushdns` (o prueba con DNS 1.1.1.1); si el túnel anterior se cerró, "
            "reinicia la celda 4 en Colab y actualiza VFXCLI_GPU_URL en `.env`."
        )
    return f"No se pudo conectar al GPU Worker ({url}): {msg}"


def _format_http_error(url: str, response: requests.Response, prefix: str) -> str:
    if response.status_code == 530:
        return (
            f"{prefix} ({url}, HTTP 530): el túnel de Cloudflare no alcanza el origen "
            "(la celda de Colab se detuvo o el túnel expiró). Reinicia la celda 4 en Colab "
            "y actualiza VFXCLI_GPU_URL y VFXCLI_GPU_TOKEN en `.env`."
        )
    detail = _extract_error_detail(response)
    return f"{prefix} ({url}, HTTP {response.status_code}): {detail}"


def check_remote_health(
    *,
    config: Optional[RemoteConfig] = None,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_HEALTH_TIMEOUT,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Consulta `GET <VFXCLI_GPU_URL>/health` y devuelve el JSON de estado del worker."""
    cfg = config if config is not None else require_remote_config(env=env, env_file=env_file)
    url = f"{cfg.base_url}/health"
    getter = session.get if session is not None else requests.get

    try:
        response = getter(url, headers=cfg.headers(), timeout=timeout)
    except requests.RequestException as exc:
        raise RemoteRequestError(_format_connection_error(url, exc)) from exc

    if response.status_code in (401, 403):
        detail = _extract_error_detail(response)
        raise RemoteAuthError(
            f"Acceso denegado en GPU Worker ({url}, HTTP {response.status_code}): {detail}. "
            "Verifica `VFXCLI_GPU_TOKEN`."
        )
    if not (200 <= response.status_code < 300):
        raise RemoteRequestError(_format_http_error(url, response, "Error de salud en GPU Worker"))

    try:
        data = response.json()
    except ValueError as exc:
        raise RemoteRequestError(f"Respuesta JSON inválida desde {url}.") from exc
    if not isinstance(data, dict):
        raise RemoteRequestError(f"Se esperaba un objeto JSON desde {url}.")
    return data


def _build_remote_payload(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    if endpoint == "blender":
        return {
            "shape": params.get("shape"),
            "params": dict(params),
        }
    if endpoint == "blender_textures":
        return {
            "pattern": params.get("pattern"),
            "params": dict(params),
        }
    if endpoint == "ai_mesh":
        payload: dict[str, Any] = {
            "prompt": params.get("prompt"),
            "max_triangles": params.get("max_triangles", 8000),
            "pivot": params.get("pivot", "bottom"),
            "seed": params.get("seed", 42),
            "provider": params.get("provider"),
            "params": dict(params),
        }
        if params.get("target_size_studs") is not None:
            payload["target_size_studs"] = params["target_size_studs"]
        return payload
    return {"params": dict(params)}


def bake_remote(
    generator: str,
    params: dict[str, Any],
    output_path: Path | str,
    *,
    config: Optional[RemoteConfig] = None,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_BAKE_TIMEOUT,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> Path:
    """Envía un trabajo a `POST <VFXCLI_GPU_URL>/bake/<generator>`, valida `.glb`/`.png` y lo guarda."""
    if not isinstance(generator, str) or not generator.strip():
        raise ValueError("El nombre de generador remoto no puede estar vacío.")
    if not isinstance(params, dict):
        raise ValueError("El argumento 'params' debe ser un diccionario.")

    cfg = config if config is not None else require_remote_config(env=env, env_file=env_file)
    endpoint = _GENERATOR_ENDPOINTS.get(generator.strip(), generator.strip())
    url = f"{cfg.base_url}/bake/{endpoint}"
    payload = _build_remote_payload(endpoint, params)

    expects_png = endpoint in _PNG_ENDPOINTS
    accept_header = (
        "image/png, application/octet-stream"
        if expects_png
        else "model/gltf-binary, application/octet-stream"
    )
    headers = {
        "Accept": accept_header,
        "Prefer": "respond-async",
        **cfg.headers(),
    }
    poster = session.post if session is not None else requests.post
    getter = session.get if session is not None else requests.get
    effective_timeout = max(timeout, DEFAULT_AI_BAKE_TIMEOUT) if endpoint == "ai_mesh" else timeout

    try:
        response = poster(url, json=payload, headers=headers, timeout=effective_timeout)
    except requests.RequestException as exc:
        raise RemoteRequestError(_format_connection_error(url, exc)) from exc

    if response.status_code in (401, 403):
        detail = _extract_error_detail(response)
        raise RemoteAuthError(
            f"Autenticación rechazada por GPU Worker ({url}, HTTP {response.status_code}): {detail}. "
            "Verifica `VFXCLI_GPU_TOKEN`."
        )

    if response.status_code == 202:
        try:
            job_meta = response.json()
        except ValueError as exc:
            raise RemoteRequestError(f"Respuesta HTTP 202 sin JSON válido desde {url}.") from exc
        poll_path = job_meta.get("poll_url") or f"/jobs/{job_meta.get('job_id', '')}"
        poll_url = poll_path if str(poll_path).startswith(("http://", "https://")) else f"{cfg.base_url}/{str(poll_path).lstrip('/')}"
        deadline = time.monotonic() + effective_timeout
        transient_errors = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RemoteRequestError(
                    f"Timeout ({effective_timeout:.0f}s) esperando trabajo remoto en {poll_url}."
                )
            time.sleep(min(DEFAULT_POLL_INTERVAL, max(0.5, remaining)))
            try:
                poll_resp = getter(
                    poll_url,
                    headers={"Accept": accept_header, **cfg.headers()},
                    timeout=min(30.0, max(5.0, remaining)),
                )
            except requests.RequestException as exc:
                transient_errors += 1
                if transient_errors >= 5:
                    raise RemoteRequestError(_format_connection_error(poll_url, exc)) from exc
                continue

            if poll_resp.status_code == 202:
                transient_errors = 0
                continue
            if poll_resp.status_code in (502, 503, 504):
                transient_errors += 1
                if transient_errors >= 5:
                    raise RemoteRequestError(_format_http_error(poll_url, poll_resp, "Fallo en GPU Worker"))
                continue
            if poll_resp.status_code in (401, 403):
                detail = _extract_error_detail(poll_resp)
                raise RemoteAuthError(
                    f"Autenticación rechazada por GPU Worker ({poll_url}, HTTP {poll_resp.status_code}): {detail}."
                )
            if not (200 <= poll_resp.status_code < 300):
                raise RemoteRequestError(_format_http_error(poll_url, poll_resp, "Fallo en GPU Worker"))

            response = poll_resp
            break
    elif not (200 <= response.status_code < 300):
        raise RemoteRequestError(_format_http_error(url, response, "Fallo en GPU Worker"))

    content_bytes = (
        validate_png_bytes(response.content, source=url)
        if expects_png
        else validate_glb_bytes(response.content, source=url)
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content_bytes)
    return target
