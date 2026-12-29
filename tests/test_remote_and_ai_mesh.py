"""Pruebas unitarias offline para `vfxcli/remote.py`, `ai_mesh.py`, `doctor` y `gpu_worker/`."""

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

import requests

from vfxcli.cli import main
from vfxcli.generators.ai_mesh import AIMeshConfigError, generate as generate_ai_mesh
from vfxcli.manifest import MeshEntry, load_manifest, save_manifest
from vfxcli.remote import (
    RemoteAuthError,
    RemoteConfigError,
    RemoteRequestError,
    bake_remote,
    check_remote_health,
    load_remote_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_GLB = b"glTF\x02\x00\x00\x00\x20\x00\x00\x00mock-glb-payload"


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


class TestRemoteAndAIMesh(unittest.TestCase):
    """Verifica cliente GPU remoto, `ai_mesh`, `--remote`, fallback automático, `doctor` y `gpu_worker`."""

    def test_remote_config_health_bake_bearer_token_glb_validation_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_file = tmp_dir / ".env"
            env_file.write_text(
                "VFXCLI_GPU_URL=https://demo.trycloudflare.com/\n"
                "VFXCLI_GPU_TOKEN=secret-token-123\n",
                encoding="utf-8",
            )

            cfg = load_remote_config(env={}, env_file=env_file)
            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertEqual(cfg.base_url, "https://demo.trycloudflare.com")
            self.assertEqual(cfg.token, "secret-token-123")
            self.assertEqual(cfg.headers(), {"Authorization": "Bearer secret-token-123"})

            # 1) GET /health envía Bearer token y devuelve JSON.
            health_resp = _mock_response(
                200,
                json_data={
                    "status": "ok",
                    "blender": {"available": True, "version": "Blender 4.2.3"},
                    "gpu": {"available": True, "devices": ["NVIDIA L4, 23034 MiB"]},
                    "ai_mesh_provider": "custom_command",
                },
            )
            with mock.patch("requests.get", return_value=health_resp) as mock_get:
                health = check_remote_health(config=cfg)
            self.assertEqual(health["status"], "ok")
            mock_get.assert_called_once()
            self.assertEqual(mock_get.call_args.args[0], "https://demo.trycloudflare.com/health")
            self.assertEqual(mock_get.call_args.kwargs["headers"]["Authorization"], "Bearer secret-token-123")

            # 2) POST /bake/blender valida cabecera b"glTF" y guarda el .glb.
            out_glb = tmp_dir / "tendrils.glb"
            ok_glb_resp = _mock_response(200, content=FAKE_GLB)
            with mock.patch("requests.post", return_value=ok_glb_resp) as mock_post:
                saved = bake_remote(
                    "blender_meshes",
                    {"shape": "organic_tendrils", "count": 4},
                    out_glb,
                    config=cfg,
                )
            self.assertEqual(saved, out_glb)
            self.assertEqual(out_glb.read_bytes(), FAKE_GLB)
            self.assertEqual(mock_post.call_args.args[0], "https://demo.trycloudflare.com/bake/blender")
            self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer secret-token-123")
            self.assertEqual(mock_post.call_args.kwargs["json"]["shape"], "organic_tendrils")

            # 3) Respuesta sin cabecera b"glTF" -> RemoteRequestError.
            bad_glb = _mock_response(200, content=b"<html>not a glb</html>")
            with mock.patch("requests.post", return_value=bad_glb):
                with self.assertRaises(RemoteRequestError) as bad_ctx:
                    bake_remote("ai_mesh", {"prompt": "skull"}, tmp_dir / "bad.glb", config=cfg)
            self.assertIn("glTF", str(bad_ctx.exception))

            # 4) 401/403 -> RemoteAuthError.
            with mock.patch("requests.post", return_value=_mock_response(401, json_data={"detail": "Unauthorized"})):
                with self.assertRaises(RemoteAuthError):
                    bake_remote("ai_mesh", {"prompt": "skull"}, tmp_dir / "unauth.glb", config=cfg)

            # 5) HTTP 500 y ConnectionError -> RemoteRequestError.
            with mock.patch("requests.post", return_value=_mock_response(500, json_data={"detail": "Worker crash"})):
                with self.assertRaises(RemoteRequestError) as srv_ctx:
                    bake_remote("ai_mesh", {"prompt": "skull"}, tmp_dir / "err.glb", config=cfg)
            self.assertIn("Worker crash", str(srv_ctx.exception))

            with mock.patch("requests.post", side_effect=requests.ConnectionError("refused")):
                with self.assertRaises(RemoteRequestError):
                    bake_remote("ai_mesh", {"prompt": "skull"}, tmp_dir / "net.glb", config=cfg)

            # 5b) Error DNS y HTTP 530 devuelven diagnóstico claro (sin volcar HTML crudo).
            with mock.patch(
                "requests.get",
                side_effect=requests.ConnectionError("NameResolutionError: getaddrinfo failed"),
            ):
                with self.assertRaises(RemoteRequestError) as dns_ctx:
                    check_remote_health(config=cfg)
            self.assertIn("flushdns", str(dns_ctx.exception))

            with mock.patch(
                "requests.get",
                return_value=_mock_response(530, text="<!doctype html><html>Cloudflare 1033</html>"),
            ):
                with self.assertRaises(RemoteRequestError) as cf_ctx:
                    check_remote_health(config=cfg)
            self.assertIn("HTTP 530", str(cf_ctx.exception))
            self.assertNotIn("<!doctype html>", str(cf_ctx.exception))

            # 6) Sin VFXCLI_GPU_URL -> RemoteConfigError.
            with self.assertRaises(RemoteConfigError):
                check_remote_health(env={}, env_file=tmp_dir / "missing.env")

    def test_ai_mesh_manifest_default_glb_providers_and_optimizer(self) -> None:
        entry = MeshEntry(name="obsidian_skull", generator="ai_mesh", params={"prompt": "obsidian skull"})
        self.assertEqual(entry.output, "meshes/obsidian_skull.glb")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_env = tmp_dir / "missing.env"

            # Prompt faltante -> ValueError.
            with self.assertRaises(ValueError):
                generate_ai_mesh({}, tmp_dir / "x.glb", env={}, env_file=missing_env)

            # Sin VFXCLI_GPU_URL ni API Key -> AIMeshConfigError claro.
            with self.assertRaises(AIMeshConfigError) as cfg_ctx:
                generate_ai_mesh({"prompt": "dragon head"}, tmp_dir / "x.glb", env={}, env_file=missing_env)
            self.assertIn("VFXCLI_GPU_URL", str(cfg_ctx.exception))

            # Proveedor remote -> POST /bake/ai_mesh.
            remote_out = tmp_dir / "remote_dragon.glb"
            with mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_GLB)) as mock_post:
                generate_ai_mesh(
                    {"prompt": "roaring dragon head", "max_triangles": 7000, "pivot": "center", "seed": 9},
                    remote_out,
                    env={"VFXCLI_GPU_URL": "https://gpu.example.com", "VFXCLI_GPU_TOKEN": "tok"},
                    env_file=missing_env,
                )
            self.assertEqual(remote_out.read_bytes(), FAKE_GLB)
            self.assertEqual(mock_post.call_args.args[0], "https://gpu.example.com/bake/ai_mesh")
            self.assertEqual(mock_post.call_args.kwargs["json"]["prompt"], "roaring dragon head")

            # Proveedor tripo + optimizador local con Blender mockeado.
            fake_blender = tmp_dir / "blender.exe"
            fake_blender.write_text("#!/bin/sh\n", encoding="utf-8")
            tripo_out = tmp_dir / "tripo_blade.glb"
            tripo_create = _mock_response(200, json_data={"data": {"task_id": "tripo-1"}})
            tripo_poll_wait = _mock_response(200, json_data={"data": {"status": "running"}})
            tripo_poll_done = _mock_response(
                200,
                json_data={"data": {"status": "success", "output": {"pbr_model": "https://cdn.tripo/m.glb"}}},
            )
            tripo_download = _mock_response(200, content=FAKE_GLB)

            opt_cmds: list[list[str]] = []

            def fake_opt_run(cmd, **_kwargs):
                opt_cmds.append(cmd)
                # roblox_optimizer.py -- raw_input.glb output_path --max-triangles ...
                dash_idx = cmd.index("--")
                Path(cmd[dash_idx + 2]).write_bytes(FAKE_GLB + b"-optimized")
                return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

            with (
                mock.patch("requests.post", return_value=tripo_create),
                mock.patch("requests.get", side_effect=[tripo_poll_wait, tripo_poll_done, tripo_download]),
                mock.patch("subprocess.run", side_effect=fake_opt_run),
            ):
                generate_ai_mesh(
                    {"prompt": "ornate blade", "provider": "tripo", "max_triangles": 6500, "pivot": "bottom"},
                    tripo_out,
                    sleep_fn=lambda _: None,
                    env={"TRIPO_API_KEY": "tripo-secret", "BLENDER_PATH": str(fake_blender)},
                    env_file=missing_env,
                )

            self.assertEqual(len(opt_cmds), 1)
            self.assertTrue(opt_cmds[0][4].endswith("roblox_optimizer.py"))
            self.assertIn("6500", opt_cmds[0])
            self.assertTrue(tripo_out.read_bytes().endswith(b"-optimized"))

            # Proveedor meshy sin Blender local -> guarda .glb descargado directo.
            meshy_out = tmp_dir / "meshy_skull.glb"
            meshy_create = _mock_response(200, json_data={"result": "meshy-42"})
            meshy_done = _mock_response(
                200,
                json_data={"status": "SUCCEEDED", "model_urls": {"glb": "https://cdn.meshy/skull.glb"}},
            )
            meshy_dl = _mock_response(200, content=FAKE_GLB)
            with (
                mock.patch("requests.post", return_value=meshy_create),
                mock.patch("requests.get", side_effect=[meshy_done, meshy_dl]),
                mock.patch("shutil.which", return_value=None),
            ):
                generate_ai_mesh(
                    {"prompt": "cracked skull", "provider": "meshy"},
                    meshy_out,
                    sleep_fn=lambda _: None,
                    env={"MESHY_API_KEY": "meshy-secret"},
                    env_file=missing_env,
                )
            self.assertEqual(meshy_out.read_bytes(), FAKE_GLB)

    def test_cli_bake_remote_flag_and_auto_fallback_respect_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "dragon_roar", "--dir", str(base)]), 0)

            manifest = load_manifest("dragon_roar", base_dir=base)
            manifest.add_mesh(MeshEntry(name="ring_cpu", generator="meshes", params={"shape": "shockwave_ring"}))
            manifest.add_mesh(
                MeshEntry(
                    name="void_tendrils",
                    generator="blender_meshes",
                    params={"shape": "organic_tendrils", "count": 4},
                )
            )
            manifest.add_mesh(
                MeshEntry(
                    name="dragon_bust",
                    generator="ai_mesh",
                    params={"prompt": "stylized roaring dragon head", "max_triangles": 7500},
                )
            )
            save_manifest(manifest, base_dir=base)

            remote_env = {
                "VFXCLI_GPU_URL": "https://colab-gpu.trycloudflare.com",
                "VFXCLI_GPU_TOKEN": "gpu-tok",
            }

            # 1) `bake --only void_tendrils --remote` delega SOLO void_tendrils a /bake/blender.
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_GLB)) as mock_post,
            ):
                out1 = io.StringIO()
                with contextlib.redirect_stdout(out1):
                    code1 = main(["bake", "dragon_roar", "--only", "void_tendrils", "--remote", "--dir", str(base)])

            self.assertEqual(code1, 0)
            self.assertIn("[bake:remote] void_tendrils", out1.getvalue())
            self.assertEqual(mock_post.call_count, 1)
            self.assertEqual(mock_post.call_args.args[0], "https://colab-gpu.trycloudflare.com/bake/blender")
            self.assertTrue((base / "effects" / "dragon_roar" / "meshes" / "void_tendrils.glb").is_file())
            self.assertFalse((base / "effects" / "dragon_roar" / "meshes" / "ring_cpu.obj").exists())
            self.assertFalse((base / "effects" / "dragon_roar" / "meshes" / "dragon_bust.glb").exists())

            after1 = load_manifest("dragon_roar", base_dir=base)
            self.assertIsNotNone(after1.get_asset("void_tendrils").generator_hash)
            self.assertIsNone(after1.get_asset("ring_cpu").generator_hash)
            self.assertIsNone(after1.get_asset("dragon_bust").generator_hash)

            # 2) Fallback automático: SIN --remote y sin Blender local, pero con VFXCLI_GPU_URL configurado.
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_GLB)) as mock_fb,
            ):
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2):
                    code2 = main(["bake", "dragon_roar", "--only", "void_tendrils", "--force", "--dir", str(base)])

            self.assertEqual(code2, 0)
            self.assertIn("[bake:remote] void_tendrils", out2.getvalue())
            self.assertEqual(mock_fb.call_count, 1)
            self.assertEqual(mock_fb.call_args.args[0], "https://colab-gpu.trycloudflare.com/bake/blender")

            # 3) `bake --only dragon_bust` (ai_mesh) usa GPU remota sin tocar los demás assets.
            with (
                mock.patch.dict("os.environ", remote_env, clear=True),
                mock.patch("requests.post", return_value=_mock_response(200, content=FAKE_GLB)) as mock_ai,
            ):
                out3 = io.StringIO()
                with contextlib.redirect_stdout(out3):
                    code3 = main(["bake", "dragon_roar", "--only", "dragon_bust", "--dir", str(base)])

            self.assertEqual(code3, 0)
            self.assertEqual(mock_ai.call_count, 1)
            self.assertEqual(mock_ai.call_args.args[0], "https://colab-gpu.trycloudflare.com/bake/ai_mesh")
            self.assertTrue((base / "effects" / "dragon_roar" / "meshes" / "dragon_bust.glb").is_file())
            self.assertFalse((base / "effects" / "dragon_roar" / "meshes" / "ring_cpu.obj").exists())
            self.assertIsNotNone(load_manifest("dragon_roar", base_dir=base).get_asset("dragon_bust").generator_hash)

    def test_cli_doctor_reports_status_and_check_remote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            env_vars = {
                "ROBLOX_API_KEY": "super-secret-roblox-key",
                "ROBLOX_CREATOR_ID": "123456",
                "VFXCLI_GPU_URL": "https://worker.example.com",
                "VFXCLI_GPU_TOKEN": "super-secret-gpu-token",
            }
            health_ok = _mock_response(
                200,
                json_data={
                    "status": "ok",
                    "blender": {"available": True, "version": "Blender 4.2.3"},
                    "gpu": {"available": True, "devices": ["NVIDIA L4, 23034 MiB"]},
                    "ai_mesh_provider": "custom_command",
                },
            )

            with (
                mock.patch.dict("os.environ", env_vars, clear=True),
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.get", return_value=health_ok),
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = main(["doctor", "--check-remote", "--dir", str(base)])

            output = stdout.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("numpy", output)
            self.assertIn("trimesh", output)
            self.assertIn("Pillow", output)
            self.assertIn("requests", output)
            self.assertIn("ROBLOX_CREATOR_ID=123456", output)
            self.assertIn("VFXCLI_GPU_URL=https://worker.example.com", output)
            self.assertIn("ai_mesh=custom_command", output)
            # Nunca debe filtrar secretos en texto plano.
            self.assertNotIn("super-secret-roblox-key", output)
            self.assertNotIn("super-secret-gpu-token", output)

            # Si --check-remote falla, doctor devuelve código 1 y reporta [ERROR].
            with (
                mock.patch.dict("os.environ", env_vars, clear=True),
                mock.patch("shutil.which", return_value=None),
                mock.patch("requests.get", side_effect=requests.ConnectionError("unreachable")),
            ):
                err_stdout = io.StringIO()
                with contextlib.redirect_stdout(err_stdout):
                    fail_code = main(["doctor", "--check-remote", "--dir", str(base)])
            self.assertEqual(fail_code, 1)
            self.assertIn("[ERROR]", err_stdout.getvalue())

    def test_gpu_worker_server_syntax_and_colab_notebook_json(self) -> None:
        server_path = REPO_ROOT / "gpu_worker" / "server.py"
        dockerfile_path = REPO_ROOT / "gpu_worker" / "Dockerfile"
        worker_reqs = REPO_ROOT / "gpu_worker" / "requirements.txt"
        notebook_path = REPO_ROOT / "gpu_worker" / "colab_worker.ipynb"
        pyproject_path = REPO_ROOT / "pyproject.toml"

        for path in (server_path, dockerfile_path, worker_reqs, notebook_path):
            self.assertTrue(path.is_file(), f"Falta archivo esperado: {path}")

        # 1) Sintaxis Python válida en gpu_worker/server.py y endpoints esperados.
        server_src = server_path.read_text(encoding="utf-8")
        tree = ast.parse(server_src, filename=str(server_path))
        func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"health", "bake_blender", "bake_ai_mesh", "verify_bearer_token"}.issubset(func_names))

        # 2) Notebook Colab JSON válido (nbformat 4) y código Python válido en celdas.
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("metadata", {}).get("accelerator"), "GPU")
        code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            raw_code = "".join(cell.get("source", []))
            py_lines = [line for line in raw_code.splitlines() if not line.lstrip().startswith("!")]
            ast.parse("\n".join(py_lines), filename=f"colab_worker.ipynb#cell_{idx}")

        # 3) FastAPI/uvicorn permanecen aislados en gpu_worker/requirements.txt, NO en pyproject.toml local.
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
        self.assertNotIn("fastapi", pyproject_text.lower())
        self.assertNotIn("uvicorn", pyproject_text.lower())
        worker_reqs_text = worker_reqs.read_text(encoding="utf-8")
        self.assertIn("fastapi", worker_reqs_text.lower())
        self.assertIn("uvicorn", worker_reqs_text.lower())


if __name__ == "__main__":
    unittest.main()
