"""Punto de entrada CLI modular de vfxcli basado en argparse."""

from __future__ import annotations

import argparse
import importlib
import inspect
from pathlib import Path
import sys
from typing import Any, Callable, Optional, Sequence

from vfxcli import __version__
from vfxcli.manifest import (
    DEFAULT_VERSION,
    EffectManifest,
    ManifestAsset,
    ManifestError,
    create_effect_scaffold,
    get_effect_dir,
    load_manifest,
    save_manifest,
)
from vfxcli.remote import (
    REMOTE_CAPABLE_GENERATORS,
    RemoteError,
    bake_remote,
    check_remote_health,
    is_remote_configured,
    load_env_values,
    load_remote_config,
)

GeneratorFn = Callable[[dict[str, Any], Path], None]
UploaderFn = Callable[[ManifestAsset, Path], str]
LuauBuilderFn = Callable[[EffectManifest, Path], Sequence[Path]]


class BackendNotImplementedError(RuntimeError):
    """Se lanza cuando aún no existe el módulo correspondiente en ``generators/`` o ``roblox/``."""


def resolve_generator(generator_name: str) -> tuple[GeneratorFn, Optional[str]]:
    """Carga dinámicamente ``vfxcli.generators.<generator_name>.generate``."""
    module_path = f"vfxcli.generators.{generator_name}"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name in (module_path, "vfxcli.generators"):
            raise BackendNotImplementedError(
                f"Generador '{generator_name}' no encontrado. "
                f"Implementa `generate(params, output_path)` en `vfxcli/generators/{generator_name}.py`."
            ) from exc
        raise

    generate_fn = getattr(module, "generate", None)
    if not callable(generate_fn):
        raise BackendNotImplementedError(
            f"El módulo '{module_path}' debe exponer una función callable `generate(params, output_path)`."
        )

    source: Optional[str]
    try:
        source = inspect.getsource(module)
    except (OSError, TypeError):
        source = None

    return generate_fn, source


def resolve_uploader() -> UploaderFn:
    """Carga dinámicamente ``vfxcli.roblox.uploader.upload_asset``."""
    module_path = "vfxcli.roblox.uploader"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name in (module_path, "vfxcli.roblox"):
            raise BackendNotImplementedError(
                "El módulo de subida a Roblox aún no está implementado. "
                "Crea `vfxcli/roblox/uploader.py` con una función `upload_asset(asset, file_path) -> str`."
            ) from exc
        raise

    upload_fn = getattr(module, "upload_asset", None)
    if not callable(upload_fn):
        raise BackendNotImplementedError(
            f"El módulo '{module_path}' debe exponer una función callable `upload_asset(asset, file_path)`."
        )
    return upload_fn


def resolve_luau_builder() -> LuauBuilderFn:
    """Carga dinámicamente ``vfxcli.roblox.luau_builder.build_luau``."""
    module_path = "vfxcli.roblox.luau_builder"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name in (module_path, "vfxcli.roblox"):
            raise BackendNotImplementedError(
                "El generador de código Luau aún no está implementado. "
                "Crea `vfxcli/roblox/luau_builder.py` con una función `build_luau(manifest, effect_dir)`."
            ) from exc
        raise

    build_fn = getattr(module, "build_luau", None)
    if not callable(build_fn):
        raise BackendNotImplementedError(
            f"El módulo '{module_path}' debe exponer una función callable `build_luau(manifest, effect_dir)`."
        )
    return build_fn


def cmd_init(args: argparse.Namespace) -> int:
    """Handler de ``vfxcli init <nombre_efecto>``."""
    effect_dir, manifest = create_effect_scaffold(
        effect_name=args.effect_name,
        base_dir=args.dir,
        version=args.version,
        force=args.force,
        with_examples=args.with_examples,
    )
    manifest_path = effect_dir / "manifest.json"
    print(f"Efecto '{manifest.name}' (v{manifest.version}) inicializado en '{effect_dir}'.")
    print(f"Manifiesto creado en: {manifest_path}")
    return 0


def cmd_bake(args: argparse.Namespace) -> int:
    """Handler de ``vfxcli bake <nombre_efecto> [--only <nombre_asset>] [--remote]``."""
    effect_dir = get_effect_dir(args.effect_name, base_dir=args.dir)
    manifest = load_manifest(args.effect_name, base_dir=args.dir)
    targets = manifest.select_assets(only=args.only)

    if not targets:
        print(f"El efecto '{manifest.name}' no tiene mallas, texturas ni audios definidos en manifest.json.")
        return 0

    use_remote_flag = bool(getattr(args, "remote", False))
    env_file = Path(args.dir) / ".env"
    baked_count = 0
    for asset in targets:
        generate_fn, generator_source = resolve_generator(asset.generator)
        expected_hash = asset.compute_hash(generator_source=generator_source)

        assert asset.output is not None
        output_path = effect_dir / asset.output

        if not args.force and not asset.needs_bake(generator_source=generator_source) and output_path.is_file():
            print(f"[skip] {asset.name}: sin cambios ({expected_hash[:19]}...).")
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        used_remote = False

        if use_remote_flag and asset.generator in REMOTE_CAPABLE_GENERATORS:
            bake_remote(asset.generator, asset.params, output_path, env_file=env_file)
            used_remote = True
        else:
            try:
                if asset.generator == "blender_textures":
                    generate_fn(asset.params, output_path, allow_remote_fallback=False)  # type: ignore[call-arg]
                else:
                    generate_fn(asset.params, output_path)
            except RuntimeError as exc:
                # Fallback inteligente a GPU remota si falta Blender local pero VFXCLI_GPU_URL está configurado.
                if (
                    asset.generator in ("blender_meshes", "blender_textures")
                    and exc.__class__.__name__ == "BlenderNotFoundError"
                    and is_remote_configured(env_file=env_file)
                ):
                    bake_remote(asset.generator, asset.params, output_path, env_file=env_file)
                    used_remote = True
                else:
                    raise

        asset.mark_baked(expected_hash)
        save_manifest(manifest, base_dir=args.dir)
        baked_count += 1
        tag = "bake:remote" if used_remote else "bake"
        print(f"[{tag}] {asset.name} -> {output_path}")

    print(
        f"Bake completado para '{manifest.name}': {baked_count} asset(s) regenerado(s) "
        f"de {len(targets)} seleccionado(s)."
    )
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    """Handler de ``vfxcli upload <nombre_efecto> [--only <nombre_asset>]``."""
    effect_dir = get_effect_dir(args.effect_name, base_dir=args.dir)
    manifest = load_manifest(args.effect_name, base_dir=args.dir)
    pending = manifest.pending_uploads(only=args.only, force=args.force)

    if not pending:
        scope = f" (filtro --only {args.only})" if args.only else ""
        print(f"No hay assets nuevos o modificados para subir en '{manifest.name}'{scope}.")
        return 0

    if args.dry_run:
        print(f"[dry-run] Assets pendientes de subida en '{manifest.name}':")
        for asset in pending:
            reason = "nuevo" if asset.asset_id is None else "modificado"
            print(f"  - {asset.name} ({asset.asset_type}, {reason}) -> {asset.output}")
        return 0

    upload_fn = resolve_uploader()
    uploaded_count = 0
    quota_skipped: list[str] = []
    for asset in pending:
        assert asset.output is not None
        file_path = effect_dir / asset.output
        if not file_path.is_file():
            raise ManifestError(
                f"No existe el archivo compilado '{file_path}' para el asset '{asset.name}'. "
                f"Ejecuta primero `vfxcli bake {manifest.name} --only {asset.name}`."
            )

        try:
            asset_id = upload_fn(asset, file_path)
        except RuntimeError as exc:
            if exc.__class__.__name__ == "RobloxAudioQuotaError":
                quota_skipped.append(asset.name)
                print(f"[WARN] Audio '{asset.name}' omitido por cuota de Roblox: {exc}")
                continue
            raise

        asset.mark_uploaded(asset_id)
        save_manifest(manifest, base_dir=args.dir)
        uploaded_count += 1
        print(f"[upload] {asset.name} -> {asset_id}")

    if quota_skipped:
        skipped_list = ", ".join(quota_skipped)
        print(
            f"[WARN] {len(quota_skipped)} audio(s) omitido(s) por límite/cuota mensual de Roblox ({skipped_list}). "
            f"Los {uploaded_count} asset(s) subidos previamente quedaron guardados en manifest.json."
        )
    else:
        print(f"Subida completada para '{manifest.name}': {uploaded_count} asset(s) actualizado(s) en manifest.json.")
    return 0


def cmd_build_luau(args: argparse.Namespace) -> int:
    """Handler de ``vfxcli build-luau <nombre_efecto>``."""
    effect_dir = get_effect_dir(args.effect_name, base_dir=args.dir)
    manifest = load_manifest(args.effect_name, base_dir=args.dir)
    build_fn = resolve_luau_builder()

    generated_files = list(build_fn(manifest, effect_dir))
    print(f"Scripts Luau generados para '{manifest.name}':")
    for script_path in generated_files:
        print(f"  - {script_path}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Handler de ``vfxcli doctor [--check-remote]`` para diagnosticar entorno local y GPU remota."""
    env_file = Path(args.dir) / ".env"
    merged_env = load_env_values(env_file=env_file)
    has_failure = False

    print(f"vfxcli doctor (v{__version__})")
    print("-" * 48)

    # 1. Dependencias Python
    print("Dependencias Python:")
    deps = (
        ("numpy", "numpy"),
        ("trimesh", "trimesh"),
        ("Pillow", "PIL"),
        ("requests", "requests"),
        ("soundfile", "soundfile"),
    )
    for display_name, module_name in deps:
        try:
            mod = importlib.import_module(module_name)
            ver = getattr(mod, "__version__", "instalado")
            print(f"  [OK] {display_name}: {ver}")
        except ImportError:
            has_failure = True
            print(f"  [MISSING] {display_name}: no instalado")

    # 2. Blender local
    print("Blender local:")
    try:
        from vfxcli.generators.blender_meshes import resolve_blender_executable

        blender_path = resolve_blender_executable(env=merged_env, env_file=env_file)
        print(f"  [OK] Blender: {blender_path}")
    except RuntimeError:
        print("  [WARN] Blender no encontrado en BLENDER_PATH ni en PATH (usa --remote o configura BLENDER_PATH)")

    # 3. Credenciales Roblox Open Cloud
    print("Roblox Open Cloud:")
    has_api_key = bool(merged_env.get("ROBLOX_API_KEY", "").strip())
    creator_id = merged_env.get("ROBLOX_CREATOR_ID", "").strip()
    creator_type = (merged_env.get("ROBLOX_CREATOR_TYPE", "user").strip() or "user").lower()
    if has_api_key and creator_id:
        print(f"  [OK] ROBLOX_API_KEY configurada | ROBLOX_CREATOR_ID={creator_id} ({creator_type})")
    else:
        missing = []
        if not has_api_key:
            missing.append("ROBLOX_API_KEY")
        if not creator_id:
            missing.append("ROBLOX_CREATOR_ID")
        print(f"  [WARN] Faltan variables para upload: {', '.join(missing)} (ver .env.example)")

    # 4. GPU Worker remoto
    print("GPU Worker remoto:")
    try:
        remote_cfg = load_remote_config(env=merged_env, env_file=env_file)
    except RemoteError as exc:
        remote_cfg = None
        has_failure = True
        print(f"  [ERROR] {exc}")

    if remote_cfg is not None:
        token_state = "token Bearer configurado" if remote_cfg.token else "sin token"
        print(f"  [OK] VFXCLI_GPU_URL={remote_cfg.base_url} ({token_state})")
        if getattr(args, "check_remote", False):
            try:
                health = check_remote_health(config=remote_cfg)
                gpu_info = health.get("gpu", {})
                blender_info = health.get("blender", {})
                ai_prov = health.get("ai_mesh_provider", "desconocido")
                ai_detail = health.get("ai_mesh") if isinstance(health.get("ai_mesh"), dict) else {}
                cycles_gpu = health.get("cycles_gpu")
                extras = []
                if cycles_gpu is not None:
                    extras.append(f"cycles_gpu={bool(cycles_gpu)}")
                vram_free = gpu_info.get("vram_free_mb")
                vram_total = gpu_info.get("vram_total_mb")
                if vram_free is not None and vram_total is not None:
                    extras.append(f"vram={vram_free}/{vram_total}MiB")
                ai_backend = ai_detail.get("backend")
                if ai_backend and ai_backend != ai_prov:
                    extras.append(f"ai_backend={ai_backend}")
                extra_suffix = (" | " + " | ".join(extras)) if extras else ""
                print(
                    f"  [OK] /health: status={health.get('status', 'ok')} | "
                    f"blender={blender_info.get('available', False)} | "
                    f"gpu={gpu_info.get('available', False)} | ai_mesh={ai_prov}{extra_suffix}"
                )
            except RemoteError as exc:
                has_failure = True
                print(f"  [ERROR] Ping /health fallido: {exc}")
    else:
        print("  [WARN] VFXCLI_GPU_URL no configurado (opcional: Google Colab o Cloud Run)")
        if getattr(args, "check_remote", False):
            print("  [WARN] Se omitió --check-remote porque VFXCLI_GPU_URL no está definido")

    # 5. Proveedores AI Mesh opcionales
    tripo_set = bool(merged_env.get("TRIPO_API_KEY", "").strip())
    meshy_set = bool(merged_env.get("MESHY_API_KEY", "").strip())
    if tripo_set or meshy_set:
        active = [name for name, ok in (("tripo", tripo_set), ("meshy", meshy_set)) if ok]
        print(f"AI Mesh proveedores externos:\n  [OK] Claves detectadas: {', '.join(active)}")

    return 1 if has_failure else 0


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser raíz y registra todos los subcomandos de ``vfxcli``."""
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--dir",
        type=Path,
        default=Path("."),
        help="Directorio raíz del proyecto donde vive la carpeta 'effects/' (por defecto: '.').",
    )

    parser = argparse.ArgumentParser(
        prog="vfxcli",
        description="Herramienta CLI modular para generar, subir y compilar VFX de Roblox.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        title="comandos",
        dest="command",
        required=True,
        metavar="<comando>",
    )

    # 1. init
    init_parser = subparsers.add_parser(
        "init",
        parents=[common_parser],
        help="Inicializa la carpeta effects/<nombre_efecto>/ y su manifest.json.",
        description="Crea la estructura de carpetas y el archivo manifest.json para un nuevo efecto VFX.",
    )
    init_parser.add_argument(
        "effect_name",
        metavar="nombre_efecto",
        help="Nombre identificador del efecto (letras, números, '-' o '_').",
    )
    init_parser.add_argument(
        "--effect-version",
        dest="version",
        default=DEFAULT_VERSION,
        help=f"Versión inicial registrada en manifest.json (por defecto: {DEFAULT_VERSION}).",
    )
    init_parser.add_argument(
        "--with-examples",
        action="store_true",
        help="Incluye una malla y un flipbook de ejemplo en manifest.json.",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe manifest.json si el efecto ya existe.",
    )
    init_parser.set_defaults(handler=cmd_init)

    # 2. bake
    bake_parser = subparsers.add_parser(
        "bake",
        parents=[common_parser],
        help="Ejecuta los generadores definidos en manifest.json.",
        description=(
            "Genera las mallas y texturas/flipbooks declarados en el manifiesto. "
            "Con --only regenera únicamente ese asset sin tocar los demás archivos."
        ),
    )
    bake_parser.add_argument(
        "effect_name",
        metavar="nombre_efecto",
        help="Nombre del efecto a generar.",
    )
    bake_parser.add_argument(
        "--only",
        metavar="nombre_asset",
        default=None,
        help="Regenera únicamente el asset indicado sin modificar otros archivos.",
    )
    bake_parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la regeneración aunque el hash del generador no haya cambiado.",
    )
    bake_parser.add_argument(
        "--remote",
        action="store_true",
        help="Delega los generadores de GPU (blender_meshes, blender_textures, ai_mesh) al servidor VFXCLI_GPU_URL.",
    )
    bake_parser.set_defaults(handler=cmd_bake)

    # 3. upload
    upload_parser = subparsers.add_parser(
        "upload",
        parents=[common_parser],
        help="Sube los assets nuevos o modificados a Roblox y actualiza manifest.json.",
        description="Detecta assets sin asset_id o modificados tras bake, los sube a Roblox y actualiza manifest.json.",
    )
    upload_parser.add_argument(
        "effect_name",
        metavar="nombre_efecto",
        help="Nombre del efecto cuyos assets se subirán.",
    )
    upload_parser.add_argument(
        "--only",
        metavar="nombre_asset",
        default=None,
        help="Sube únicamente el asset indicado (si es nuevo o fue modificado).",
    )
    upload_parser.add_argument(
        "--force",
        action="store_true",
        help="Sube los assets seleccionados aunque su hash coincida con el ya subido.",
    )
    upload_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra qué assets se subirían sin ejecutar la subida.",
    )
    upload_parser.set_defaults(handler=cmd_upload)

    # 4. build-luau
    build_luau_parser = subparsers.add_parser(
        "build-luau",
        parents=[common_parser],
        help="Genera el ModuleScript y el script de preview en Luau.",
        description="Compila el ModuleScript principal del efecto y el script de preview usando manifest.json.",
    )
    build_luau_parser.add_argument(
        "effect_name",
        metavar="nombre_efecto",
        help="Nombre del efecto para generar los scripts Luau.",
    )
    build_luau_parser.set_defaults(handler=cmd_build_luau)

    # 5. doctor
    doctor_parser = subparsers.add_parser(
        "doctor",
        parents=[common_parser],
        help="Diagnostica dependencias Python, Blender local, credenciales Roblox y GPU Worker remoto.",
        description="Comprueba el estado del entorno local y opcionalmente hace ping a VFXCLI_GPU_URL/health.",
    )
    doctor_parser.add_argument(
        "--check-remote",
        action="store_true",
        help="Ejecuta GET /health contra VFXCLI_GPU_URL para verificar el GPU Worker en vivo.",
    )
    doctor_parser.set_defaults(handler=cmd_doctor)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada principal para consola y pruebas."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return int(args.handler(args))
    except (ManifestError, BackendNotImplementedError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
