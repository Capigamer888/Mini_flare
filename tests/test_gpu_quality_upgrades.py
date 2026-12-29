"""Pruebas unitarias offline para mejoras de calidad GPU (Cycles volumétrico, PBR bake y AI Mesh)."""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from gpu_worker import ai_mesh_runner
from vfxcli.cli import main
from vfxcli.generators.blender_meshes import BLENDER_SCRIPTS_DIR
from vfxcli.generators.blender_textures import (
    VALID_PATTERNS,
    generate as generate_blender_texture,
)
from vfxcli.manifest import TextureEntry, load_manifest, save_manifest
from vfxcli.remote import (
    REMOTE_CAPABLE_GENERATORS,
    RemoteRequestError,
    bake_remote,
    load_remote_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRmock-volumetric-flipbook"
FAKE_GLB = b"glTF\x02\x00\x00\x00\x20\x00\x00\x00mock-pbr-glb"


def _mock_response(
    status_code: int = 200,
    *,
    json_data: dict | None = None,
    content: bytes = b"",
    text: str = "",
) -> mock.Mock:
    resp = mock.Mock()
    resp.status_code = status_code
    resp.content = content
    resp.text = text if text else (json.dumps(json_data) if json_data is not None else "")
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON body")
    return resp


class TestGpuQualityUpgrades(unittest.TestCase):
    """Cubre `blender_textures`, respuestas PNG en `remote.py`, Cycles PBR, `ai_mesh_runner.py` y Colab."""

    def test_remote_bake_supports_png_for_blender_textures_and_validates_magic(self) -> None:
        self.assertIn("blender_textures", REMOTE_CAPABLE_GENERATORS)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_file = tmp_dir / ".env"
            env_file.write_text(
                "VFXCLI_GPU_URL=https://gpu-cycles.example.com\n"
                "VFXCLI_GPU_TOKEN=tok-cycles-42\n",
                encoding="utf-8",
            )
            cfg = load_remote_config(env={}, env_file=env_file)
            assert cfg is not None

            out_png = tmp_dir / "abyss_smoke.png"
            with mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_PNG)) as mock_post:
                saved = bake_remote(
                    "blender_textures",
                    {"pattern": "abyss_smoke", "grid": 4, "size": 1024, "samples": 24},
                    out_png,
                    config=cfg,
                )

            self.assertEqual(saved, out_png)
            self.assertEqual(out_png.read_bytes(), FAKE_PNG)
            self.assertEqual(mock_post.call_args.args[0], "https://gpu-cycles.example.com/bake/blender_textures")
            self.assertEqual(mock_post.call_args.kwargs["json"]["pattern"], "abyss_smoke")
            self.assertIn("image/png", mock_post.call_args.kwargs["headers"]["Accept"])

            # Respuesta corrupta sin cabecera PNG -> RemoteRequestError.
            with mock.patch("requests.post", return_value=_mock_response(200, content=b"not-a-png-file")):
                with self.assertRaises(RemoteRequestError) as bad_ctx:
                    bake_remote("blender_textures", {"pattern": "energy_vortex"}, tmp_dir / "bad.png", config=cfg)
            self.assertIn("PNG", str(bad_ctx.exception))

            # Los endpoints .glb siguen exigiendo cabecera glTF.
            with mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_PNG)):
                with self.assertRaises(RemoteRequestError):
                    bake_remote("blender_meshes", {"shape": "organic_tendrils"}, tmp_dir / "bad.glb", config=cfg)

    def test_blender_textures_local_subprocess_validation_and_auto_remote_fallback(self) -> None:
        self.assertEqual(set(VALID_PATTERNS), {"abyss_smoke", "energy_vortex", "ground_fissure_pbr"})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_blender = tmp_dir / "blender.exe"
            fake_blender.write_text("#!/bin/sh\n", encoding="utf-8")
            missing_env = tmp_dir / "missing.env"

            # Patrón o grid inválido -> ValueError.
            with self.assertRaises(ValueError):
                generate_blender_texture({"pattern": "unknown_vol"}, tmp_dir / "x.png", env={}, env_file=missing_env)
            with self.assertRaises(ValueError):
                generate_blender_texture(
                    {"pattern": "abyss_smoke", "grid": 3},
                    tmp_dir / "x.png",
                    env={},
                    env_file=missing_env,
                )

            # 1) Ejecución local mockeada para los 3 patrones volumétricos.
            for pattern in VALID_PATTERNS:
                with self.subTest(pattern=pattern):
                    out_png = tmp_dir / f"{pattern}.png"
                    captured: dict[str, object] = {}

                    def fake_run(cmd, **_kwargs):
                        captured["cmd"] = cmd
                        cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                        captured["cfg"] = cfg
                        Path(cfg["output_path"]).write_bytes(FAKE_PNG)
                        return subprocess.CompletedProcess(cmd, 0, stdout="Cycles OK", stderr="")

                    with mock.patch("subprocess.run", side_effect=fake_run):
                        res = generate_blender_texture(
                            {"pattern": pattern, "grid": 4, "size": 1024, "samples": 16, "seed": 2049},
                            out_png,
                            env={"BLENDER_PATH": str(fake_blender)},
                            env_file=missing_env,
                        )

                    self.assertEqual(res, out_png.resolve())
                    self.assertEqual(out_png.read_bytes(), FAKE_PNG)
                    cmd = captured["cmd"]
                    assert isinstance(cmd, list)
                    self.assertTrue(Path(cmd[4]).name == "volumetric_flipbook.py")
                    cfg = captured["cfg"]
                    assert isinstance(cfg, dict)
                    self.assertEqual(cfg["pattern"], pattern)

            # 2) Sin Blender local pero con VFXCLI_GPU_URL -> fallback automático a POST /bake/blender_textures.
            fb_png = tmp_dir / "fallback_smoke.png"
            with (
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_PNG)) as mock_post,
            ):
                res_fb = generate_blender_texture(
                    {"pattern": "abyss_smoke", "grid": [4, 4], "size": 1024},
                    fb_png,
                    env={"VFXCLI_GPU_URL": "https://colab.example.com", "VFXCLI_GPU_TOKEN": "t"},
                    env_file=missing_env,
                )
            self.assertEqual(res_fb, fb_png.resolve())
            self.assertEqual(fb_png.read_bytes(), FAKE_PNG)
            self.assertEqual(mock_post.call_args.args[0], "https://colab.example.com/bake/blender_textures")

    def test_cli_bake_and_doctor_with_blender_textures_and_extended_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "eclipse_test", "--dir", str(base)]), 0)

            manifest = load_manifest("eclipse_test", base_dir=base)
            manifest.add_texture(
                TextureEntry(
                    name="vol_smoke",
                    kind="flipbook",
                    generator="blender_textures",
                    params={"pattern": "abyss_smoke", "grid": 4, "size": 1024},
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="cpu_crack",
                    kind="flipbook",
                    generator="textures",
                    params={"pattern": "crack_spread", "grid": 4, "size": 128},
                )
            )
            save_manifest(manifest, base_dir=base)

            remote_env = {
                "VFXCLI_GPU_URL": "https://colab.example.com",
                "VFXCLI_GPU_TOKEN": "secret-tok",
            }

            # 1) `bake --remote --only vol_smoke` llama a /bake/blender_textures y deja intacto cpu_crack.
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_PNG)) as mock_post,
            ):
                out1 = io.StringIO()
                with contextlib.redirect_stdout(out1):
                    code1 = main(["bake", "eclipse_test", "--only", "vol_smoke", "--remote", "--dir", str(base)])
            self.assertEqual(code1, 0)
            self.assertIn("[bake:remote] vol_smoke", out1.getvalue())
            self.assertEqual(mock_post.call_args.args[0], "https://colab.example.com/bake/blender_textures")
            self.assertTrue((base / "effects" / "eclipse_test" / "textures" / "vol_smoke.png").is_file())
            self.assertFalse((base / "effects" / "eclipse_test" / "textures" / "cpu_crack.png").exists())

            # 2) Fallback automático en CLI cuando falta Blender local.
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_PNG)) as mock_fb,
            ):
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2):
                    code2 = main(["bake", "eclipse_test", "--only", "vol_smoke", "--force", "--dir", str(base)])
            self.assertEqual(code2, 0)
            self.assertIn("[bake:remote] vol_smoke", out2.getvalue())
            self.assertEqual(mock_fb.call_count, 1)

            # 3) `doctor --check-remote` muestra cycles_gpu, vram y ai_backend sin filtrar secretos.
            health_payload = {
                "status": "ok",
                "blender": {"available": True, "version": "Blender 4.2.3 LTS"},
                "gpu": {
                    "available": True,
                    "devices": ["NVIDIA L4, 23034 MiB"],
                    "vram_total_mb": 23034,
                    "vram_free_mb": 22100,
                },
                "cycles_gpu": True,
                "ai_mesh_provider": "custom_command",
                "ai_mesh": {
                    "available": True,
                    "provider": "custom_command",
                    "backend": "hunyuan3d-2",
                    "vram_total_mb": 23034,
                    "vram_free_mb": 22100,
                },
            }
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.get", return_value=_mock_response(200, json_data=health_payload)),
            ):
                doc_out = io.StringIO()
                with contextlib.redirect_stdout(doc_out):
                    code_doc = main(["doctor", "--check-remote", "--dir", str(base)])
            text = doc_out.getvalue()
            self.assertEqual(code_doc, 0)
            self.assertIn("cycles_gpu=True", text)
            self.assertIn("vram=22100/23034MiB", text)
            self.assertIn("ai_backend=hunyuan3d-2", text)
            self.assertNotIn("secret-tok", text)

    def test_ast_syntax_for_volumetric_flipbook_pbr_optimizer_server_and_ai_runner(self) -> None:
        targets = {
            BLENDER_SCRIPTS_DIR / "volumetric_flipbook.py": {
                "configure_cycles_gpu",
                "main",
                "_build_abyss_smoke_scene",
                "_build_energy_vortex_scene",
                "_build_ground_fissure_pbr_scene",
            },
            BLENDER_SCRIPTS_DIR / "roblox_optimizer.py": {
                "bake_pbr_material",
                "configure_cycles_bake_device",
                "optimize_and_export",
                "export_glb",
            },
            REPO_ROOT / "gpu_worker" / "ai_mesh_runner.py": {
                "detect_gpu_vram_gb",
                "select_vram_tier",
                "choose_backend",
                "release_vram",
                "optimize_output_glb",
                "main",
            },
            REPO_ROOT / "gpu_worker" / "server.py": {
                "health",
                "bake_blender",
                "bake_blender_textures",
                "bake_ai_mesh",
            },
        }

        for path, required_funcs in targets.items():
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_file(), f"Falta archivo esperado: {path}")
                src = path.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(path))
                funcs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
                missing = required_funcs - funcs
                self.assertFalse(missing, f"Faltan funciones {missing} en {path.name}")

    def test_ai_mesh_runner_vram_tiers_backend_selection_and_cleanup(self) -> None:
        # >= 18 GB VRAM (L4 / A100) -> alta calidad con pintura PBR.
        tier_l4 = ai_mesh_runner.select_vram_tier(24.0)
        self.assertEqual(tier_l4["tier"], "high_vram")
        self.assertTrue(tier_l4["enable_paint"])
        self.assertIn("Hunyuan3D-2", tier_l4["hunyuan_repo"])

        # 12-17 GB VRAM (T4) -> modo ligero fp16 con offloading para evitar OOM.
        tier_t4 = ai_mesh_runner.select_vram_tier(15.0)
        self.assertEqual(tier_t4["tier"], "mid_vram_t4")
        self.assertFalse(tier_t4["enable_paint"])
        self.assertTrue(tier_t4["cpu_offload"])
        self.assertIn("2mini", tier_t4["hunyuan_repo"])

        # Selección de backend según disponibilidad.
        b_high, _ = ai_mesh_runner.choose_backend(24.0, installed=["hunyuan3d", "shap_e"])
        self.assertEqual(b_high, "hunyuan3d")
        b_t4, _ = ai_mesh_runner.choose_backend(15.0, installed=["triposr", "shap_e"])
        self.assertEqual(b_t4, "triposr")
        b_fallback, _ = ai_mesh_runner.choose_backend(15.0, installed=["shap_e"])
        self.assertEqual(b_fallback, "shap_e")

        with self.assertRaises(RuntimeError):
            ai_mesh_runner.choose_backend(15.0, installed=[])

        # Limpieza segura de VRAM sin requerir PyTorch instalado.
        dummy = object()
        ai_mesh_runner.release_vram(dummy)

        # CLI arg parser acepta todos los argumentos esperados por AI_MESH_COMMAND.
        parsed = ai_mesh_runner.build_arg_parser().parse_args(
            ["--prompt", "victorian porcelain mask", "--output", "mask.glb", "--seed", "7", "--max-triangles", "6500", "--pivot", "center"]
        )
        self.assertEqual(parsed.prompt, "victorian porcelain mask")
        self.assertEqual(parsed.max_triangles, 6500)
        self.assertEqual(parsed.pivot, "center")

    def test_colab_notebook_is_valid_json_with_ai_mesh_cell_and_valid_python(self) -> None:
        nb_path = REPO_ROOT / "gpu_worker" / "colab_worker.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("metadata", {}).get("accelerator"), "GPU")

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        joined_all = "\n".join("".join(c.get("source", [])) for c in code_cells)
        self.assertIn("ENABLE_AI_MESH = True", joined_all)
        self.assertIn("AI_MESH_COMMAND", joined_all)
        self.assertIn("ai_mesh_runner.py", joined_all)
        self.assertIn("localhost.run", joined_all)
        self.assertIn("cycles_gpu", joined_all)

        for idx, cell in enumerate(code_cells):
            raw = "".join(cell.get("source", []))
            py_lines = [line for line in raw.splitlines() if not line.lstrip().startswith("!")]
            ast.parse("\n".join(py_lines), filename=f"colab_worker.ipynb#cell_{idx}")


if __name__ == "__main__":
    unittest.main()
