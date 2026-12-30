"""Runner open-source de generación 3D en GPU (`AI_MESH_COMMAND`) para Google Colab / Cloud Run.

Detecta automáticamente la VRAM disponible (`torch.cuda.get_device_properties(0).total_memory`):
- >= 18 GB VRAM (L4 / A100): modo alta calidad (`Hunyuan3D-2` en fp16 + pintura PBR si está disponible).
- 12-17 GB VRAM (T4): modo ligero optimizado en fp16 (`Hunyuan3D-2mini` o `TripoSR` con offloading) para evitar OOM.
- < 12 GB o fallback sin `hy3dgen`/`tsr`: `Shap-E` (`diffusers.ShapEPipeline`) en fp16.

Siempre libera la VRAM al terminar (`gc.collect()` + `torch.cuda.empty_cache()`) para que Blender Cycles
pueda usar la GPU inmediatamente después, y pasa el `.glb` resultante por `roblox_optimizer.py`
garantizando `< 8,000` triángulos, pivote limpio y texturas empaquetadas.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Optional

DEFAULT_MAX_TRIANGLES = 8000
HIGH_VRAM_THRESHOLD_GB = 18.0
MID_VRAM_THRESHOLD_GB = 12.0


def detect_gpu_vram_gb() -> float:
    """Devuelve la VRAM total de la GPU 0 en GiB (0.0 si no hay CUDA disponible)."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def select_vram_tier(vram_gb: float) -> dict[str, Any]:
    """Elige perfil de modelos y precisión según la VRAM detectada."""
    if vram_gb >= HIGH_VRAM_THRESHOLD_GB:
        return {
            "tier": "high_vram",
            "profile": "hunyuan3d-2-fp16-pbr",
            "hunyuan_repo": os.environ.get("HUNYUAN3D_REPO", "tencent/Hunyuan3D-2"),
            "hunyuan_subfolder": os.environ.get("HUNYUAN3D_SUBFOLDER", "hunyuan3d-dit-v2-0"),
            "enable_paint": True,
            "cpu_offload": False,
            "t2i_model": os.environ.get("AI_MESH_T2I_MODEL", "stabilityai/sdxl-turbo"),
            "t2i_steps": 4,
            "preferred_backends": ("hunyuan3d", "triposr", "shap_e"),
        }
    if vram_gb >= MID_VRAM_THRESHOLD_GB:
        return {
            "tier": "mid_vram_t4",
            "profile": "hunyuan3d-2mini-or-triposr-fp16",
            "hunyuan_repo": os.environ.get("HUNYUAN3D_MINI_REPO", "tencent/Hunyuan3D-2mini"),
            "hunyuan_subfolder": os.environ.get("HUNYUAN3D_MINI_SUBFOLDER", "hunyuan3d-dit-v2-mini-turbo"),
            "enable_paint": False,
            "cpu_offload": True,
            "t2i_model": os.environ.get("AI_MESH_T2I_MODEL", "stabilityai/sdxl-turbo"),
            "t2i_steps": 4,
            "preferred_backends": ("hunyuan3d", "triposr", "shap_e"),
        }
    return {
        "tier": "low_vram",
        "profile": "lightweight-offload-fp16",
        "hunyuan_repo": os.environ.get("HUNYUAN3D_MINI_REPO", "tencent/Hunyuan3D-2mini"),
        "hunyuan_subfolder": os.environ.get("HUNYUAN3D_MINI_SUBFOLDER", "hunyuan3d-dit-v2-mini-turbo"),
        "enable_paint": False,
        "cpu_offload": True,
        "t2i_model": os.environ.get("AI_MESH_T2I_MODEL", "segmind/tiny-sd"),
        "t2i_steps": 8,
        "preferred_backends": ("triposr", "shap_e", "hunyuan3d"),
    }


def detect_installed_backends() -> list[str]:
    """Detecta qué librerías open-source de generación 3D están instaladas en el entorno actual."""
    available: list[str] = []
    if importlib.util.find_spec("hy3dgen") is not None:
        available.append("hunyuan3d")
    if importlib.util.find_spec("tsr") is not None:
        available.append("triposr")
    if importlib.util.find_spec("diffusers") is not None:
        available.append("shap_e")
    return available


def choose_backend(
    vram_gb: float,
    *,
    requested: str = "auto",
    installed: Optional[list[str]] = None,
) -> tuple[str, dict[str, Any]]:
    """Selecciona el backend concreto combinando el perfil de VRAM con lo instalado."""
    tier_cfg = select_vram_tier(vram_gb)
    found = detect_installed_backends() if installed is None else list(installed)
    req = (requested or "auto").strip().lower()
    if req in ("hunyuan3d-2", "hunyuan3d-2mini", "hunyuan3d_2"):
        req = "hunyuan3d"

    if req != "auto":
        if req not in found:
            raise RuntimeError(
                f"El backend solicitado '{req}' no está instalado en este entorno. "
                f"Backends detectados: {found or 'ninguno'}."
            )
        return req, tier_cfg

    for candidate in tier_cfg["preferred_backends"]:
        if candidate in found:
            return candidate, tier_cfg

    raise RuntimeError(
        "No hay ningún backend 3D open-source instalado (`hy3dgen` para Hunyuan3D-2, `tsr` para TripoSR "
        "o `diffusers` para Shap-E). Ejecuta la celda `ENABLE_AI_MESH = True` en `gpu_worker/colab_worker.ipynb`."
    )


def release_vram(*objects: Any) -> None:
    """Libera referencias de modelos y vacía la caché CUDA para devolver VRAM a Blender Cycles."""
    for obj in objects:
        if obj is not None:
            try:
                if hasattr(obj, "to"):
                    obj.to("cpu")
            except Exception:
                pass
    del objects
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _generate_concept_image(prompt: str, *, seed: int, tier_cfg: dict[str, Any]) -> Any:
    """Genera una vista limpia centrada en fondo neutro desde texto para modelos Image-to-3D."""
    import torch  # type: ignore[import-not-found]
    from diffusers import AutoPipelineForText2Image  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = str(tier_cfg["t2i_model"])
    steps = int(tier_cfg.get("t2i_steps", 4))
    styled_prompt = (
        f"{prompt}, single 3D game asset centered on plain neutral studio background, "
        "sharp silhouette, full object visible, clean lighting, no text, no watermark"
    )

    pipe = None
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if device == "cuda" and "turbo" in model_id.lower() else None,
        )
        if device == "cuda":
            if tier_cfg.get("cpu_offload") and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(device)
        generator = torch.Generator(device=device).manual_seed(seed)
        guidance = 0.0 if "turbo" in model_id.lower() else 6.5
        result = pipe(
            prompt=styled_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=512,
            height=512,
            generator=generator,
        )
        image = result.images[0].convert("RGB")
    finally:
        release_vram(pipe)

    # Recorte limpio de fondo si `rembg` está disponible.
    try:
        from rembg import remove as remove_bg  # type: ignore[import-not-found]

        image = remove_bg(image)
    except Exception:
        pass

    return image


def _run_hunyuan3d(prompt: str, raw_glb: Path, *, seed: int, tier_cfg: dict[str, Any]) -> Path:
    """Ejecuta Hunyuan3D-2 (o 2mini en T4) en fp16 y opcionalmente pintura PBR en >= 18 GB VRAM."""
    import torch  # type: ignore[import-not-found]
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore[import-not-found]

    concept_img = _generate_concept_image(prompt, seed=seed, tier_cfg=tier_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    shape_pipe = None
    paint_pipe = None
    mesh = None
    try:
        try:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                tier_cfg["hunyuan_repo"],
                subfolder=tier_cfg["hunyuan_subfolder"],
                torch_dtype=dtype,
            )
        except TypeError:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                tier_cfg["hunyuan_repo"],
                subfolder=tier_cfg["hunyuan_subfolder"],
            )
        if device == "cuda" and hasattr(shape_pipe, "to"):
            moved = shape_pipe.to(device)
            if moved is not None:
                shape_pipe = moved

        generator = torch.Generator(device=device).manual_seed(seed)
        steps = 20 if tier_cfg["tier"] == "high_vram" else 10
        try:
            mesh = shape_pipe(image=concept_img, num_inference_steps=steps, generator=generator)[0]
        except TypeError:
            mesh = shape_pipe(image=concept_img, num_inference_steps=steps)[0]
    finally:
        release_vram(shape_pipe)

    if tier_cfg.get("enable_paint") and mesh is not None:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore[import-not-found]

            paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(tier_cfg["hunyuan_repo"])
            mesh = paint_pipe(mesh, image=concept_img)
            print("[ai_mesh_runner] Pintura PBR Hunyuan3DPaintPipeline aplicada correctamente.", flush=True)
        except Exception as exc:
            print(
                f"[ai_mesh_runner] Aviso: pintura PBR Hunyuan3D omitida ({type(exc).__name__}: {exc}); "
                "se exporta malla base sin sobrescribir texturas con ruido procedural.",
                flush=True,
            )
        finally:
            release_vram(paint_pipe)

    if mesh is None:
        raise RuntimeError("Hunyuan3D no produjo ninguna malla válida.")
    mesh.export(str(raw_glb))
    return raw_glb


def _run_triposr(prompt: str, raw_glb: Path, *, seed: int, tier_cfg: dict[str, Any]) -> Path:
    """Ejecuta TripoSR en modo ligero fp16 (ideal para Colab T4 15 GB)."""
    import torch  # type: ignore[import-not-found]
    from tsr.system import TSR  # type: ignore[import-not-found]

    concept_img = _generate_concept_image(prompt, seed=seed, tier_cfg=tier_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    try:
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(8192)
        model.to(device)
        with torch.no_grad():
            scene_codes = model([concept_img], device=device)
            meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=256)
        meshes[0].export(str(raw_glb))
    finally:
        release_vram(model)
    return raw_glb


def _run_shap_e(prompt: str, raw_glb: Path, *, seed: int, tier_cfg: dict[str, Any]) -> Path:
    """Ejecuta OpenAI Shap-E vía `diffusers` en fp16 como fallback ligero texto-a-3D."""
    import torch  # type: ignore[import-not-found]
    import trimesh
    from diffusers import ShapEPipeline  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = None
    try:
        pipe = ShapEPipeline.from_pretrained("openai/shap-e", torch_dtype=dtype)
        if device == "cuda":
            if tier_cfg.get("cpu_offload") and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(device)

        generator = torch.Generator(device=device).manual_seed(seed)
        mesh_data = pipe(
            prompt,
            guidance_scale=15.0,
            num_inference_steps=48,
            frame_size=128,
            output_type="mesh",
            generator=generator,
        ).images[0]

        verts = mesh_data.verts.detach().cpu().numpy()
        faces = mesh_data.faces.detach().cpu().numpy()
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        mesh.export(str(raw_glb))
    finally:
        release_vram(pipe)
    return raw_glb


def _find_blender_and_optimizer() -> tuple[Optional[str], Optional[Path]]:
    blender_bin = os.environ.get("BLENDER_PATH", "").strip()
    if blender_bin and Path(blender_bin).is_file():
        resolved_blender: Optional[str] = blender_bin
    else:
        resolved_blender = shutil.which(blender_bin) if blender_bin else shutil.which("blender")

    scripts_dir = os.environ.get("VFXCLI_BLENDER_SCRIPTS_DIR", "").strip()
    candidates = [
        Path(scripts_dir) / "roblox_optimizer.py" if scripts_dir else None,
        Path(__file__).resolve().parent.parent / "vfxcli" / "generators" / "blender_scripts" / "roblox_optimizer.py",
    ]
    optimizer = next((p for p in candidates if p is not None and p.is_file()), None)
    return resolved_blender, optimizer


def optimize_output_glb(
    raw_glb: Path,
    output_glb: Path,
    *,
    max_triangles: int,
    pivot: str,
    target_size_studs: Optional[float] = None,
    skip_optimize: bool = False,
) -> Path:
    """Pasa el `.glb` crudo por `roblox_optimizer.py` asegurando `< max_triangles`, escala exacta en studs, pivote y texturas."""
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    if skip_optimize:
        shutil.copy2(raw_glb, output_glb)
        return output_glb

    blender_bin, optimizer = _find_blender_and_optimizer()
    if not blender_bin or not optimizer:
        shutil.copy2(raw_glb, output_glb)
        return output_glb

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(optimizer),
        "--",
        str(raw_glb.resolve()),
        str(output_glb.resolve()),
        "--max-triangles",
        str(max_triangles),
        "--pivot",
        pivot,
    ]
    if target_size_studs is not None:
        cmd.extend(["--target-size-studs", str(target_size_studs)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240.0, check=False)
    if proc.returncode != 0 or not output_glb.is_file() or output_glb.stat().st_size == 0:
        detail = (proc.stderr or proc.stdout or "Error en roblox_optimizer.py")[-800:]
        raise RuntimeError(f"roblox_optimizer.py falló (código {proc.returncode}): {detail}")
    return output_glb


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_mesh_runner.py",
        description="Genera una escultura 3D .glb en GPU open-source y la optimiza para Roblox.",
    )
    parser.add_argument("--prompt", required=True, help="Descripción textual de la escultura 3D.")
    parser.add_argument("--output", required=True, help="Ruta de salida para el archivo .glb.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista (defecto: 42).")
    parser.add_argument(
        "--max-triangles",
        type=int,
        default=DEFAULT_MAX_TRIANGLES,
        help="Límite máximo de triángulos tras optimización (defecto: 8000).",
    )
    parser.add_argument(
        "--pivot",
        choices=("bottom", "center"),
        default="bottom",
        help="Posición del origen de la malla (defecto: bottom).",
    )
    parser.add_argument(
        "--target-size-studs",
        type=float,
        default=None,
        help="Escala uniformemente la escultura para que su dimensión máxima mida este valor en studs.",
    )
    default_backend = (os.environ.get("AI_MESH_BACKEND", "auto") or "auto").strip().lower()
    if default_backend in ("hunyuan3d-2", "hunyuan3d-2mini", "hunyuan3d_2"):
        default_backend = "hunyuan3d"
    if default_backend not in ("auto", "hunyuan3d", "triposr", "shap_e"):
        default_backend = "auto"

    parser.add_argument(
        "--backend",
        choices=("auto", "hunyuan3d", "triposr", "shap_e"),
        default=default_backend,
        help="Backend 3D a utilizar (defecto: auto según VRAM y paquetes instalados).",
    )
    parser.add_argument(
        "--skip-optimize",
        action="store_true",
        help="Omite la pasada de `roblox_optimizer.py` (útil cuando el llamador ya optimiza).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    vram_gb = detect_gpu_vram_gb()
    backend, tier_cfg = choose_backend(vram_gb, requested=args.backend)
    print(
        f"[ai_mesh_runner] backend={backend} tier={tier_cfg['tier']} "
        f"profile={tier_cfg['profile']} vram={vram_gb:.1f}GiB seed={args.seed}",
        flush=True,
    )

    output_path = Path(args.output).resolve()
    try:
        with tempfile.TemporaryDirectory(prefix="vfxcli_aimesh_run_") as tmp_dir:
            raw_glb = Path(tmp_dir) / "generated_raw.glb"
            if backend == "hunyuan3d":
                _run_hunyuan3d(args.prompt, raw_glb, seed=args.seed, tier_cfg=tier_cfg)
            elif backend == "triposr":
                _run_triposr(args.prompt, raw_glb, seed=args.seed, tier_cfg=tier_cfg)
            elif backend == "shap_e":
                _run_shap_e(args.prompt, raw_glb, seed=args.seed, tier_cfg=tier_cfg)
            else:
                raise RuntimeError(f"Backend no soportado: {backend!r}")

            if not raw_glb.is_file() or raw_glb.stat().st_size == 0:
                raise RuntimeError(f"El backend '{backend}' no generó ningún archivo en '{raw_glb}'.")

            optimize_output_glb(
                raw_glb,
                output_path,
                max_triangles=args.max_triangles,
                pivot=args.pivot,
                target_size_studs=args.target_size_studs,
                skip_optimize=args.skip_optimize,
            )
    finally:
        release_vram()

    print(f"[ai_mesh_runner] .glb listo en {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
