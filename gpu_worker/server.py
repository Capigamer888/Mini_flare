"""Servidor FastAPI ligero para ejecutar Blender Cycles GPU y generación `ai_mesh` en GPU remota.

Desplegable en Google Colab (`gpu_worker/colab_worker.ipynb`) o Google Cloud Run (`gpu_worker/Dockerfile`).
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
import requests

GLB_MAGIC = b"glTF"
PNG_PREFIX = b"\x89PNG"
DEFAULT_BLENDER_TIMEOUT = 240.0
DEFAULT_BLENDER_TEX_TIMEOUT = 300.0
DEFAULT_AI_TIMEOUT = 600.0
MAX_STORED_JOBS = 16

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()

BLENDER_SHAPE_SCRIPTS: dict[str, str] = {
    "organic_tendrils": "organic_tendrils.py",
    "sculpted_spike_cluster": "sculpted_spike_cluster.py",
    "cloth_ribbon": "cloth_ribbon.py",
    "victorian_briefcase": "victorian_briefcase.py",
    "puppet_crossbar": "puppet_crossbar.py",
}
BLENDER_TEXTURE_PATTERNS: tuple[str, ...] = (
    "abyss_smoke",
    "energy_vortex",
    "ground_fissure_pbr",
)

TRIPO_TASK_URL = "https://api.tripo3d.ai/v2/openapi/task"
MESHY_TEXT_TO_3D_URL = "https://api.meshy.ai/openapi/v2/text-to-3d"

app = FastAPI(
    title="vfxcli GPU Worker",
    version="0.2.0",
    description=(
        "Worker remoto para hornear mallas PBR en Blender Cycles GPU, flipbooks volumétricos RGBA "
        "y esculturas AI 3D open-source optimizadas para Roblox."
    ),
)


class BlenderBakeRequest(BaseModel):
    """Solicitud para `POST /bake/blender`."""

    shape: str
    params: dict[str, Any] = Field(default_factory=dict)


class BlenderTextureBakeRequest(BaseModel):
    """Solicitud para `POST /bake/blender_textures`."""

    pattern: str
    params: dict[str, Any] = Field(default_factory=dict)


class AIMeshBakeRequest(BaseModel):
    """Solicitud para `POST /bake/ai_mesh`."""

    prompt: str = Field(..., min_length=1)
    max_triangles: int = Field(default=8000, ge=64, le=9999)
    pivot: str = Field(default="bottom", pattern="^(bottom|center)$")
    target_size_studs: Optional[float] = Field(default=None, gt=0.0)
    seed: int = Field(default=42)
    provider: Optional[str] = Field(default=None)
    params: dict[str, Any] = Field(default_factory=dict)


def _resolve_scripts_dir() -> Path:
    configured = os.environ.get("VFXCLI_BLENDER_SCRIPTS_DIR", "").strip()
    if configured:
        return Path(configured)
    repo_candidate = Path(__file__).resolve().parent.parent / "vfxcli" / "generators" / "blender_scripts"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path("/app/vfxcli/generators/blender_scripts")


def _find_blender() -> Optional[str]:
    configured = os.environ.get("BLENDER_PATH", "").strip()
    if configured:
        candidate = Path(configured)
        if candidate.is_file():
            return str(candidate)
        resolved = shutil.which(configured)
        if resolved:
            return resolved
    return shutil.which("blender")


def _probe_blender() -> dict[str, Any]:
    blender_bin = _find_blender()
    if not blender_bin:
        return {"available": False, "path": None, "version": None}
    version_line = None
    try:
        proc = subprocess.run(
            [blender_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            version_line = proc.stdout.splitlines()[0].strip()
    except (OSError, subprocess.TimeoutExpired):
        version_line = None
    return {"available": True, "path": blender_bin, "version": version_line}


def _probe_gpu() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {
            "available": False,
            "devices": [],
            "vram_total_mb": None,
            "vram_free_mb": None,
        }
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            devices: list[str] = []
            vram_total_mb: Optional[int] = None
            vram_free_mb: Optional[int] = None
            for idx, raw_line in enumerate(proc.stdout.splitlines()):
                line = raw_line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    name, total_s, free_s = parts[0], parts[1], parts[2]
                    devices.append(f"{name}, {total_s} MiB")
                    if idx == 0:
                        try:
                            vram_total_mb = int(float(total_s))
                            vram_free_mb = int(float(free_s))
                        except ValueError:
                            pass
                else:
                    devices.append(line)
            return {
                "available": bool(devices),
                "devices": devices,
                "vram_total_mb": vram_total_mb,
                "vram_free_mb": vram_free_mb,
            }
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {
        "available": False,
        "devices": [],
        "vram_total_mb": None,
        "vram_free_mb": None,
    }


def _probe_cycles_gpu(blender_info: dict[str, Any], gpu_info: dict[str, Any]) -> bool:
    """Indica si Blender Cycles dispone de GPU CUDA en este worker."""
    if not (blender_info.get("available") and gpu_info.get("available")):
        return False
    env_override = os.environ.get("VFXCLI_CYCLES_GPU", "").strip().lower()
    if env_override in ("0", "false", "no"):
        return False
    return True


def _detect_ai_mesh_provider() -> str:
    if os.environ.get("AI_MESH_COMMAND", "").strip():
        return "custom_command"
    if os.environ.get("TRIPO_API_KEY", "").strip():
        return "tripo"
    if os.environ.get("MESHY_API_KEY", "").strip():
        return "meshy"
    return "none"


def _probe_ai_mesh(gpu_info: dict[str, Any]) -> dict[str, Any]:
    provider = _detect_ai_mesh_provider()
    backend = os.environ.get("AI_MESH_BACKEND", "").strip() or provider
    return {
        "available": provider != "none",
        "provider": provider,
        "backend": backend,
        "vram_total_mb": gpu_info.get("vram_total_mb"),
        "vram_free_mb": gpu_info.get("vram_free_mb"),
    }


def verify_bearer_token(authorization: Optional[str] = Header(default=None)) -> None:
    """Valida `Authorization: Bearer <VFXCLI_GPU_TOKEN>` únicamente cuando el token está configurado."""
    expected = os.environ.get("VFXCLI_GPU_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Falta cabecera Authorization: Bearer <token>.")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Token Bearer inválido.")


def _validate_glb(data: bytes) -> bytes:
    if len(data) < 12 or not data.startswith(GLB_MAGIC):
        raise HTTPException(status_code=500, detail="El archivo generado no es un .glb válido.")
    return data


def _validate_png(data: bytes) -> bytes:
    if len(data) < 8 or not data.startswith(PNG_PREFIX):
        raise HTTPException(status_code=500, detail="El archivo generado no es un .png válido.")
    return data


def _want_async(prefer: Optional[str]) -> bool:
    return bool(prefer and "respond-async" in prefer.lower())


def _submit_async_job(fn: Callable[[], Response]) -> JSONResponse:
    """Lanza un bake pesado en hilo de fondo y devuelve HTTP 202 con `/jobs/{job_id}` para polling corto."""
    job_id = uuid.uuid4().hex[:16]
    record: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "started_at": time.monotonic(),
    }
    with _JOBS_LOCK:
        while len(_JOBS) >= MAX_STORED_JOBS:
            oldest_key = next(iter(_JOBS))
            _JOBS.pop(oldest_key, None)
        _JOBS[job_id] = record

    def _runner() -> None:
        try:
            resp = fn()
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id].update(
                        {
                            "status": "done",
                            "content": bytes(resp.body),
                            "media_type": resp.media_type or "application/octet-stream",
                            "finished_at": time.monotonic(),
                        }
                    )
        except HTTPException as exc:
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id].update(
                        {
                            "status": "error",
                            "status_code": exc.status_code,
                            "detail": str(exc.detail),
                            "finished_at": time.monotonic(),
                        }
                    )
        except Exception as exc:
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id].update(
                        {
                            "status": "error",
                            "status_code": 500,
                            "detail": f"{type(exc).__name__}: {exc}",
                            "finished_at": time.monotonic(),
                        }
                    )

    threading.Thread(target=_runner, daemon=True).start()
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "running",
            "poll_url": f"/jobs/{job_id}",
        },
    )


def _glb_has_embedded_images(glb_path: Path) -> bool:
    """Inspecciona la cabecera JSON del `.glb` para saber si ya trae texturas PBR empaquetadas."""
    try:
        raw = glb_path.read_bytes()
        if len(raw) < 20 or not raw.startswith(GLB_MAGIC):
            return False
        json_len = int.from_bytes(raw[12:16], "little")
        gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
        return bool(gltf.get("images"))
    except Exception:
        return False


def _run_roblox_optimizer(
    blender_bin: str,
    raw_input_path: Path,
    optimized_glb_path: Path,
    *,
    max_triangles: int,
    pivot: str,
    target_size_studs: Optional[float] = None,
    material_preset: Optional[str] = None,
    primary_color: Optional[str] = None,
    accent_color: Optional[str] = None,
    texture_size: Optional[int] = None,
    seed: Optional[int] = None,
) -> bytes:
    optimizer = _resolve_scripts_dir() / "roblox_optimizer.py"
    if not optimizer.is_file():
        raise HTTPException(status_code=500, detail=f"No se encontró `roblox_optimizer.py` en '{optimizer}'.")

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(optimizer),
        "--",
        str(raw_input_path),
        str(optimized_glb_path),
        "--max-triangles",
        str(max_triangles),
        "--pivot",
        pivot,
    ]
    if target_size_studs is not None:
        cmd.extend(["--target-size-studs", str(target_size_studs)])
    if material_preset and material_preset.strip().lower() != "none":
        cmd.extend(["--material-preset", material_preset.strip().lower()])
    if primary_color:
        cmd.extend(["--primary-color", str(primary_color)])
    if accent_color:
        cmd.extend(["--accent-color", str(accent_color)])
    if texture_size is not None:
        cmd.extend(["--texture-size", str(int(texture_size))])
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=DEFAULT_BLENDER_TIMEOUT,
        check=False,
    )
    if proc.returncode != 0 or not optimized_glb_path.is_file() or optimized_glb_path.stat().st_size == 0:
        detail = (proc.stderr or proc.stdout or "Error desconocido")[-800:]
        raise HTTPException(status_code=500, detail=f"Fallo en roblox_optimizer.py: {detail}")
    return _validate_glb(optimized_glb_path.read_bytes())


def _run_ai_command_hook(
    command_template: str,
    *,
    prompt: str,
    output_path: Path,
    seed: int,
    max_triangles: int,
    pivot: str,
    target_size_studs: Optional[float] = None,
) -> Path:
    """Ejecuta `AI_MESH_COMMAND` sin shell=True sustituyendo placeholders de forma segura."""
    tokens = shlex.split(command_template)
    substitutions = {
        "{prompt}": prompt,
        "{output}": str(output_path),
        "{seed}": str(seed),
        "{max_triangles}": str(max_triangles),
        "{pivot}": pivot,
        "{target_size_studs}": "" if target_size_studs is None else str(target_size_studs),
    }
    cmd: list[str] = []
    for token in tokens:
        expanded = token
        for placeholder, value in substitutions.items():
            expanded = expanded.replace(placeholder, value)
        cmd.append(expanded)

    if not cmd:
        raise HTTPException(status_code=500, detail="AI_MESH_COMMAND está vacío tras parsearlo.")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=DEFAULT_AI_TIMEOUT,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "Error en AI_MESH_COMMAND")[-800:]
        raise HTTPException(status_code=500, detail=f"AI_MESH_COMMAND falló (código {proc.returncode}): {detail}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise HTTPException(
            status_code=500,
            detail=f"AI_MESH_COMMAND terminó con éxito pero no generó '{output_path}'.",
        )
    return output_path


def _generate_via_tripo_api(prompt: str, seed: int, api_key: str) -> bytes:
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.post(
        TRIPO_TASK_URL,
        json={"type": "text_to_model", "prompt": prompt, "model_seed": seed},
        headers=headers,
        timeout=60.0,
    )
    if not (200 <= resp.status_code < 300):
        raise HTTPException(status_code=502, detail=f"Tripo API HTTP {resp.status_code}: {resp.text[:240]}")
    task_id = (resp.json().get("data") or {}).get("task_id")
    if not task_id:
        raise HTTPException(status_code=502, detail="Tripo API no devolvió task_id.")

    deadline = time.monotonic() + DEFAULT_AI_TIMEOUT
    while time.monotonic() < deadline:
        poll = requests.get(f"{TRIPO_TASK_URL}/{task_id}", headers=headers, timeout=60.0)
        data = (poll.json() or {}).get("data") or {}
        status = str(data.get("status", "")).lower()
        if status == "success":
            out = data.get("output") or {}
            glb_url = out.get("pbr_model") or out.get("model") or out.get("base_model")
            if not glb_url:
                raise HTTPException(status_code=502, detail="Tripo API no devolvió URL de modelo.")
            dl = requests.get(glb_url, timeout=120.0)
            return _validate_glb(dl.content)
        if status in ("failed", "cancelled", "banned", "expired"):
            raise HTTPException(status_code=502, detail=f"Tripo tarea fallida: {status}")
        time.sleep(2.5)
    raise HTTPException(status_code=504, detail="Timeout esperando a Tripo API.")


def _generate_via_meshy_api(prompt: str, seed: int, max_triangles: int, api_key: str) -> bytes:
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.post(
        MESHY_TEXT_TO_3D_URL,
        json={
            "mode": "preview",
            "prompt": prompt,
            "seed": seed,
            "target_polycount": max_triangles,
        },
        headers=headers,
        timeout=60.0,
    )
    if not (200 <= resp.status_code < 300):
        raise HTTPException(status_code=502, detail=f"Meshy API HTTP {resp.status_code}: {resp.text[:240]}")
    task_id = resp.json().get("result")
    if not task_id:
        raise HTTPException(status_code=502, detail="Meshy API no devolvió task_id.")

    deadline = time.monotonic() + DEFAULT_AI_TIMEOUT
    while time.monotonic() < deadline:
        poll = requests.get(f"{MESHY_TEXT_TO_3D_URL}/{task_id}", headers=headers, timeout=60.0)
        data = poll.json() or {}
        status = str(data.get("status", "")).upper()
        if status == "SUCCEEDED":
            glb_url = (data.get("model_urls") or {}).get("glb")
            if not glb_url:
                raise HTTPException(status_code=502, detail="Meshy API no devolvió model_urls.glb.")
            dl = requests.get(glb_url, timeout=120.0)
            return _validate_glb(dl.content)
        if status in ("FAILED", "EXPIRED", "CANCELED"):
            raise HTTPException(status_code=502, detail=f"Meshy tarea fallida: {status}")
        time.sleep(2.5)
    raise HTTPException(status_code=504, detail="Timeout esperando a Meshy API.")


@app.get("/health", dependencies=[Depends(verify_bearer_token)])
def health() -> dict[str, Any]:
    """Reporta estado del worker, Blender Cycles GPU, VRAM libre/total y proveedor `ai_mesh`."""
    blender_info = _probe_blender()
    gpu_info = _probe_gpu()
    cycles_gpu = _probe_cycles_gpu(blender_info, gpu_info)
    ai_info = _probe_ai_mesh(gpu_info)
    return {
        "status": "ok",
        "blender": blender_info,
        "gpu": gpu_info,
        "cycles_gpu": cycles_gpu,
        "ai_mesh_provider": ai_info["provider"],
        "ai_mesh": ai_info,
        "endpoints": [
            "/health",
            "/bake/blender",
            "/bake/blender_textures",
            "/bake/ai_mesh",
        ],
    }


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_bearer_token)])
def poll_job(job_id: str) -> Response:
    """Devuelve HTTP 202 mientras corre, HTTP 200 con `.glb`/`.png` al terminar, o el error correspondiente."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Trabajo '{job_id}' no encontrado o expirado.")
        status = job["status"]
        if status == "running":
            elapsed = round(time.monotonic() - float(job["started_at"]), 1)
            return JSONResponse(
                status_code=202,
                content={"job_id": job_id, "status": "running", "elapsed_s": elapsed},
            )
        if status == "error":
            code = int(job.get("status_code", 500))
            detail = str(job.get("detail", "Error en trabajo remoto"))
            raise HTTPException(status_code=code, detail=detail)
        content = bytes(job["content"])
        media_type = str(job.get("media_type", "application/octet-stream"))
    return Response(content=content, media_type=media_type)


def _execute_bake_blender(req: BlenderBakeRequest) -> Response:
    script_name = BLENDER_SHAPE_SCRIPTS.get(req.shape)
    if not script_name:
        valid = ", ".join(sorted(BLENDER_SHAPE_SCRIPTS))
        raise HTTPException(status_code=400, detail=f"Shape inválido: {req.shape!r}. Válidos: {valid}.")

    blender_bin = _find_blender()
    if not blender_bin:
        raise HTTPException(status_code=503, detail="Blender no está instalado en este GPU Worker.")

    script_path = _resolve_scripts_dir() / script_name
    if not script_path.is_file():
        raise HTTPException(status_code=500, detail=f"Script no encontrado en worker: '{script_path}'.")

    with tempfile.TemporaryDirectory(prefix="vfxcli_worker_blender_") as tmp_dir:
        tmp = Path(tmp_dir)
        out_glb = tmp / f"{req.shape}.glb"
        cfg_path = tmp / "config.json"
        merged_params = {**req.params, "shape": req.shape}
        cfg_path.write_text(
            json.dumps({"shape": req.shape, "output_path": str(out_glb), "params": merged_params}),
            encoding="utf-8",
        )

        cmd = [
            blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            str(cfg_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=DEFAULT_BLENDER_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="Timeout ejecutando Blender en GPU Worker.") from exc

        if proc.returncode != 0 or not out_glb.is_file() or out_glb.stat().st_size == 0:
            detail = (proc.stderr or proc.stdout or "Error ejecutando Blender")[-800:]
            raise HTTPException(status_code=500, detail=f"Blender falló (código {proc.returncode}): {detail}")

        glb_bytes = _validate_glb(out_glb.read_bytes())

    return Response(content=glb_bytes, media_type="model/gltf-binary")


@app.post("/bake/blender", dependencies=[Depends(verify_bearer_token)])
@app.post("/bake/blender_meshes", dependencies=[Depends(verify_bearer_token)])
def bake_blender(
    req: BlenderBakeRequest,
    prefer: Optional[str] = Header(default=None),
) -> Response:
    """Ejecuta un script `bpy` de `vfxcli/generators/blender_scripts/` y devuelve el `.glb` (con PBR opcional)."""
    if _want_async(prefer):
        return _submit_async_job(lambda: _execute_bake_blender(req))
    return _execute_bake_blender(req)


def _execute_bake_blender_textures(req: BlenderTextureBakeRequest) -> Response:
    if req.pattern not in BLENDER_TEXTURE_PATTERNS:
        valid = ", ".join(BLENDER_TEXTURE_PATTERNS)
        raise HTTPException(
            status_code=400,
            detail=f"Patrón volumétrico inválido: {req.pattern!r}. Válidos: {valid}.",
        )

    blender_bin = _find_blender()
    if not blender_bin:
        raise HTTPException(status_code=503, detail="Blender no está instalado en este GPU Worker.")

    script_path = _resolve_scripts_dir() / "volumetric_flipbook.py"
    if not script_path.is_file():
        raise HTTPException(status_code=500, detail=f"Script volumétrico no encontrado en worker: '{script_path}'.")

    with tempfile.TemporaryDirectory(prefix="vfxcli_worker_btex_") as tmp_dir:
        tmp = Path(tmp_dir)
        out_png = tmp / f"{req.pattern}.png"
        cfg_path = tmp / "config.json"
        merged_params = {**req.params, "pattern": req.pattern}
        cfg_path.write_text(
            json.dumps({"pattern": req.pattern, "output_path": str(out_png), "params": merged_params}),
            encoding="utf-8",
        )

        cmd = [
            blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            str(cfg_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=DEFAULT_BLENDER_TEX_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(
                status_code=504,
                detail="Timeout ejecutando Blender Cycles volumétrico en GPU Worker.",
            ) from exc

        if proc.returncode != 0 or not out_png.is_file() or out_png.stat().st_size == 0:
            detail = (proc.stderr or proc.stdout or "Error ejecutando Blender Cycles")[-800:]
            raise HTTPException(status_code=500, detail=f"Blender Cycles falló (código {proc.returncode}): {detail}")

        png_bytes = _validate_png(out_png.read_bytes())

    return Response(content=png_bytes, media_type="image/png")


@app.post("/bake/blender_textures", dependencies=[Depends(verify_bearer_token)])
def bake_blender_textures(
    req: BlenderTextureBakeRequest,
    prefer: Optional[str] = Header(default=None),
) -> Response:
    """Renderiza un flipbook volumétrico RGBA (`1024x1024`) con Blender Cycles GPU y devuelve PNG."""
    if _want_async(prefer):
        return _submit_async_job(lambda: _execute_bake_blender_textures(req))
    return _execute_bake_blender_textures(req)


def _execute_bake_ai_mesh(req: AIMeshBakeRequest) -> Response:
    ai_cmd = os.environ.get("AI_MESH_COMMAND", "").strip()
    tripo_key = os.environ.get("TRIPO_API_KEY", "").strip()
    meshy_key = os.environ.get("MESHY_API_KEY", "").strip()
    requested_provider = (req.provider or "").strip().lower()

    target_size = req.target_size_studs
    if target_size is None and req.params.get("target_size_studs") is not None:
        target_size = float(req.params["target_size_studs"])

    with tempfile.TemporaryDirectory(prefix="vfxcli_worker_ai_") as tmp_dir:
        tmp = Path(tmp_dir)
        raw_glb = tmp / "raw_mesh.glb"
        opt_glb = tmp / "optimized_mesh.glb"

        if ai_cmd and requested_provider in ("", "remote", "custom_command"):
            _run_ai_command_hook(
                ai_cmd,
                prompt=req.prompt,
                output_path=raw_glb,
                seed=req.seed,
                max_triangles=req.max_triangles,
                pivot=req.pivot,
                target_size_studs=target_size,
            )
        elif (requested_provider == "tripo" or (not requested_provider or requested_provider == "remote")) and tripo_key:
            raw_glb.write_bytes(_generate_via_tripo_api(req.prompt, req.seed, tripo_key))
        elif (requested_provider == "meshy" or (not requested_provider or requested_provider == "remote")) and meshy_key:
            raw_glb.write_bytes(_generate_via_meshy_api(req.prompt, req.seed, req.max_triangles, meshy_key))
        else:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No hay backend configurado para `ai_mesh` en este GPU Worker. "
                    "Define `AI_MESH_COMMAND` (ej. `gpu_worker/ai_mesh_runner.py` en Colab) o `TRIPO_API_KEY` / `MESHY_API_KEY`."
                ),
            )

        blender_bin = _find_blender()
        if blender_bin:
            # NUNCA sobrescribir una textura pintada existente de Hunyuan3D/Tripo/Meshy con ruido procedural,
            # y solo aplicar material_preset si fue pedido explícitamente cuando la malla llegó sin texturas.
            has_tex = _glb_has_embedded_images(raw_glb)
            req_preset = req.params.get("material_preset")
            apply_preset = req_preset if (req_preset and str(req_preset).strip().lower() != "none" and not has_tex) else None
            final_bytes = _run_roblox_optimizer(
                blender_bin,
                raw_glb,
                opt_glb,
                max_triangles=req.max_triangles,
                pivot=req.pivot,
                target_size_studs=target_size,
                material_preset=apply_preset,
                primary_color=req.params.get("primary_color") if apply_preset else None,
                accent_color=req.params.get("accent_color") if apply_preset else None,
                texture_size=req.params.get("texture_size", 1024) if apply_preset else None,
                seed=req.seed if apply_preset else None,
            )
        else:
            final_bytes = _validate_glb(raw_glb.read_bytes())

    return Response(content=final_bytes, media_type="model/gltf-binary")


@app.post("/bake/ai_mesh", dependencies=[Depends(verify_bearer_token)])
def bake_ai_mesh(
    req: AIMeshBakeRequest,
    prefer: Optional[str] = Header(default=None),
) -> Response:
    """Genera una escultura orgánica con `AI_MESH_COMMAND` o API 3D y la optimiza con `roblox_optimizer.py`."""
    if _want_async(prefer):
        return _submit_async_job(lambda: _execute_bake_ai_mesh(req))
    return _execute_bake_ai_mesh(req)
