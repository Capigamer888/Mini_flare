"""Subida de assets VFX a Roblox mediante la Open Cloud Assets API v1."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional

import requests
import trimesh

from vfxcli.manifest import ManifestAsset

OPEN_CLOUD_ASSETS_BASE_URL = "https://apis.roblox.com/assets/v1"
OPEN_CLOUD_CREATE_ASSET_URL = f"{OPEN_CLOUD_ASSETS_BASE_URL}/assets"

DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_POLL_TIMEOUT = 120.0
DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_MAX_POLL_INTERVAL = 8.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BASE_DELAY = 1.0


class RobloxUploadError(RuntimeError):
    """Error base para fallos al subir assets mediante Roblox Open Cloud."""


class RobloxConfigError(RobloxUploadError):
    """Error de configuración de credenciales o creador de Roblox."""


class RobloxAuthError(RobloxUploadError):
    """Error de autenticación o permisos (HTTP 401/403) en Roblox Open Cloud."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RobloxRateLimitError(RobloxUploadError):
    """Error cuando se agotan los reintentos tras respuestas HTTP 429."""

    def __init__(self, message: str, *, status_code: Optional[int] = 429) -> None:
        super().__init__(message)
        self.status_code = status_code


class RobloxAudioQuotaError(RobloxUploadError):
    """Error cuando se agota la cuota mensual o de permisos de subida de Audio en Roblox."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RobloxOperationError(RobloxUploadError):
    """Error cuando la operación asíncrona de Roblox falla o expira el timeout."""


@dataclass(frozen=True)
class RobloxConfig:
    """Configuración de autenticación y propietario para la Assets API."""

    api_key: str
    creator_id: str
    creator_type: str = "user"

    def creator_payload(self) -> dict[str, str]:
        """Devuelve el bloque `creationContext.creator` (`userId` o `groupId`)."""
        if self.creator_type == "group":
            return {"groupId": self.creator_id}
        return {"userId": self.creator_id}


@dataclass(frozen=True)
class UploadPayload:
    """Archivo binario y metadatos listos para enviarse como `multipart/form-data`."""

    asset_type: str
    content_type: str
    filename: str
    content: bytes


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


def load_roblox_config(
    *,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path | str] = None,
) -> RobloxConfig:
    """Carga `ROBLOX_API_KEY`, `ROBLOX_CREATOR_ID` y `ROBLOX_CREATOR_TYPE`.

    Las variables de entorno reales siempre tienen prioridad sobre `.env`.
    """
    merged: dict[str, str] = {}
    dotenv_path = Path(env_file) if env_file is not None else Path.cwd() / ".env"
    merged.update(_parse_dotenv(dotenv_path))
    merged.update(dict(os.environ if env is None else env))

    api_key = merged.get("ROBLOX_API_KEY", "").strip()
    if not api_key:
        raise RobloxConfigError(
            "Falta la variable de entorno ROBLOX_API_KEY. "
            "Configúrala en tu terminal o en un archivo `.env` local con permisos `asset:read` y `asset:write`."
        )

    creator_id = merged.get("ROBLOX_CREATOR_ID", "").strip()
    if not creator_id:
        raise RobloxConfigError(
            "Falta la variable de entorno ROBLOX_CREATOR_ID (User ID o Group ID propietario del asset)."
        )

    creator_type = merged.get("ROBLOX_CREATOR_TYPE", "user").strip().lower() or "user"
    if creator_type not in ("user", "group"):
        raise RobloxConfigError(
            f"ROBLOX_CREATOR_TYPE inválido: {creator_type!r}. Debe ser 'user' o 'group'."
        )

    return RobloxConfig(
        api_key=api_key,
        creator_id=creator_id,
        creator_type=creator_type,
    )


def convert_obj_to_glb(file_path: Path) -> bytes:
    """Convierte un archivo `.obj` a `.glb` en memoria usando `trimesh`."""
    try:
        loaded = trimesh.load(file_path, process=False)
        glb_bytes = loaded.export(file_type="glb")
    except Exception as exc:
        raise RobloxUploadError(
            f"Error al convertir '{file_path}' de .obj a .glb en memoria: {exc}"
        ) from exc

    if isinstance(glb_bytes, bytearray):
        glb_bytes = bytes(glb_bytes)
    if not isinstance(glb_bytes, bytes) or not glb_bytes:
        raise RobloxUploadError(f"La conversión de '{file_path}' a .glb no produjo datos válidos.")
    return glb_bytes


def prepare_upload_payload(file_path: Path | str) -> UploadPayload:
    """Mapea la extensión del archivo local al tipo y contenido esperado por Open Cloud."""
    path = Path(file_path)
    if not path.is_file():
        raise RobloxUploadError(f"No se encontró el archivo a subir: '{path}'.")

    suffix = path.suffix.lower()
    if suffix == ".png":
        return UploadPayload(
            asset_type="Decal",
            content_type="image/png",
            filename=path.name,
            content=path.read_bytes(),
        )
    if suffix == ".obj":
        return UploadPayload(
            asset_type="Model",
            content_type="model/gltf-binary",
            filename=f"{path.stem}.glb",
            content=convert_obj_to_glb(path),
        )
    if suffix == ".glb":
        return UploadPayload(
            asset_type="Model",
            content_type="model/gltf-binary",
            filename=path.name,
            content=path.read_bytes(),
        )
    if suffix == ".fbx":
        return UploadPayload(
            asset_type="Model",
            content_type="model/fbx",
            filename=path.name,
            content=path.read_bytes(),
        )
    if suffix == ".ogg":
        return UploadPayload(
            asset_type="Audio",
            content_type="audio/ogg",
            filename=path.name,
            content=path.read_bytes(),
        )
    if suffix == ".mp3":
        return UploadPayload(
            asset_type="Audio",
            content_type="audio/mpeg",
            filename=path.name,
            content=path.read_bytes(),
        )

    raise RobloxUploadError(
        f"Extensión de archivo no soportada para Roblox Open Cloud: '{suffix}'. "
        "Formatos admitidos: .png, .obj, .glb, .fbx, .ogg, .mp3."
    )


def _extract_error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:300] if text else f"HTTP {response.status_code}"

    if isinstance(body, dict):
        if isinstance(body.get("message"), str) and body["message"].strip():
            return body["message"].strip()
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"].strip()
        if isinstance(err, str) and err.strip():
            return err.strip()
    return json.dumps(body, ensure_ascii=False)[:300]


def _parse_retry_after(response: requests.Response, fallback: float) -> float:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return fallback
    try:
        parsed = float(raw)
        return max(0.0, parsed)
    except ValueError:
        return fallback


def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    files: Optional[dict[str, Any]] = None,
    session: Optional[requests.Session] = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Ejecuta una petición HTTP con manejo de 401/403 y reintento ante 429 (rate limit)."""
    sender = getattr(session, method.lower()) if session is not None else getattr(requests, method.lower())

    for attempt in range(max_retries + 1):
        kwargs: dict[str, Any] = {
            "headers": headers,
            "timeout": request_timeout,
        }
        if files is not None:
            kwargs["files"] = files

        try:
            response = sender(url, **kwargs)
        except requests.RequestException as exc:
            raise RobloxUploadError(f"Error de red comunicándose con Roblox Open Cloud ({url}): {exc}") from exc

        status = response.status_code
        if 200 <= status < 300:
            return response

        detail = _extract_error_message(response)
        if status in (401, 403):
            raise RobloxAuthError(
                f"Autenticación/autorización rechazada por Roblox Open Cloud (HTTP {status}): {detail}. "
                "Verifica ROBLOX_API_KEY, permisos (`asset:read`, `asset:write`) y ROBLOX_CREATOR_ID.",
                status_code=status,
            )

        if status == 429:
            if attempt < max_retries:
                backoff = retry_base_delay * (2**attempt)
                delay = _parse_retry_after(response, fallback=backoff)
                sleep_fn(delay)
                continue
            raise RobloxRateLimitError(
                f"Límite de tasa excedido en Roblox Open Cloud (HTTP 429) tras {max_retries + 1} intentos: {detail}",
                status_code=429,
            )

        raise RobloxUploadError(
            f"Error de Roblox Open Cloud (HTTP {status}) en {method.upper()} {url}: {detail}"
        )

    raise RobloxRateLimitError("No se pudo completar la petición tras reintentos.")


def _build_operation_url(operation_path: str) -> str:
    """Normaliza `path` devuelto por Open Cloud a la URL completa de polling."""
    cleaned = operation_path.strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    cleaned = cleaned.lstrip("/")
    if cleaned.startswith("assets/v1/"):
        cleaned = cleaned[len("assets/v1/") :]
    return f"{OPEN_CLOUD_ASSETS_BASE_URL}/{cleaned}"


def _extract_asset_id_from_operation(data: dict[str, Any]) -> str:
    """Extrae `response.assetId` cuando una operación finalizó y devuelve `rbxassetid://<id>`."""
    err = data.get("error")
    if err:
        if isinstance(err, dict):
            code = err.get("code", "")
            msg = err.get("message", json.dumps(err, ensure_ascii=False))
            prefix = f"[código {code}] " if code != "" else ""
            raise RobloxOperationError(f"La operación de Roblox falló: {prefix}{msg}")
        raise RobloxOperationError(f"La operación de Roblox falló: {err}")

    resp = data.get("response")
    if not isinstance(resp, dict) or not resp.get("assetId"):
        raise RobloxOperationError(
            "La operación de Roblox finalizó (`done=True`) pero no incluyó `response.assetId`."
        )

    raw_id = str(resp["assetId"]).strip()
    if raw_id.startswith("rbxassetid://"):
        return raw_id
    return f"rbxassetid://{raw_id}"


def poll_operation(
    operation_data: dict[str, Any],
    *,
    headers: dict[str, str],
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_poll_interval: float = DEFAULT_MAX_POLL_INTERVAL,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> str:
    """Hace polling sobre `GET /assets/v1/{operation_path}` hasta que `done == True`."""
    if operation_data.get("done") is True:
        return _extract_asset_id_from_operation(operation_data)

    raw_path = operation_data.get("path")
    if not raw_path and operation_data.get("operationId"):
        raw_path = f"operations/{operation_data['operationId']}"
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RobloxOperationError(
            "La respuesta inicial de Roblox Open Cloud no incluyó `path` ni `operationId` para polling."
        )

    poll_url = _build_operation_url(raw_path)
    deadline = clock_fn() + max(0.0, timeout)
    delay = max(0.05, poll_interval)

    while True:
        remaining = deadline - clock_fn()
        if remaining <= 0:
            raise RobloxOperationError(
                f"Timeout ({timeout:.1f}s) esperando a que finalice la operación '{raw_path}' en Roblox."
            )

        sleep_fn(min(delay, remaining))

        response = _request_with_retry(
            "GET",
            poll_url,
            headers=headers,
            session=session,
            request_timeout=request_timeout,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RobloxOperationError(
                f"Respuesta JSON inválida al consultar operación '{raw_path}'."
            ) from exc

        if isinstance(payload, dict) and payload.get("done") is True:
            return _extract_asset_id_from_operation(payload)

        delay = min(max_poll_interval, delay * 1.5)


def upload_asset(
    asset: ManifestAsset,
    file_path: Path | str,
    *,
    config: Optional[RobloxConfig] = None,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_poll_interval: float = DEFAULT_MAX_POLL_INTERVAL,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    env_file: Optional[Path | str] = None,
) -> str:
    """Sube un asset local a Roblox Open Cloud y devuelve ``"rbxassetid://<id>"``.

    Firma compatible con `vfxcli.cli.resolve_uploader`: ``upload_asset(asset, file_path) -> str``.
    """
    cfg = config if config is not None else load_roblox_config(env_file=env_file)
    payload = prepare_upload_payload(file_path)

    request_metadata = {
        "assetType": payload.asset_type,
        "displayName": asset.name,
        "description": f"Generated and uploaded by vfxcli ({asset.name})",
        "creationContext": {
            "creator": cfg.creator_payload(),
        },
    }

    headers = {"x-api-key": cfg.api_key}
    files = {
        "request": (None, json.dumps(request_metadata, ensure_ascii=False), "application/json"),
        "fileContent": (payload.filename, payload.content, payload.content_type),
    }

    try:
        response = _request_with_retry(
            "POST",
            OPEN_CLOUD_CREATE_ASSET_URL,
            headers=headers,
            files=files,
            session=session,
            request_timeout=request_timeout,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
    except (RobloxAuthError, RobloxRateLimitError) as exc:
        if payload.asset_type == "Audio" and getattr(exc, "status_code", None) in (403, 429):
            raise RobloxAudioQuotaError(
                f"Cuota mensual o permiso de subida de Audio rechazado por Roblox (HTTP {exc.status_code}) "
                f"para '{asset.name}': {exc}. Tus mallas y texturas ya subidas no se ven afectadas.",
                status_code=exc.status_code,
            ) from exc
        raise

    try:
        operation_data = response.json()
    except ValueError as exc:
        raise RobloxOperationError(
            "Respuesta JSON inválida al iniciar la subida en Roblox Open Cloud."
        ) from exc

    if not isinstance(operation_data, dict):
        raise RobloxOperationError("La respuesta de Roblox Open Cloud debe ser un objeto JSON.")

    try:
        return poll_operation(
            operation_data,
            headers=headers,
            session=session,
            timeout=timeout,
            poll_interval=poll_interval,
            max_poll_interval=max_poll_interval,
            request_timeout=request_timeout,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
    except RobloxOperationError as exc:
        low_msg = str(exc).lower()
        if payload.asset_type == "Audio" and any(k in low_msg for k in ("quota", "limit", "monthly")):
            raise RobloxAudioQuotaError(
                f"Cuota mensual de Audio de Roblox alcanzada para '{asset.name}': {exc}. "
                "Tus mallas y texturas ya subidas se conservan intactas."
            ) from exc
        raise
