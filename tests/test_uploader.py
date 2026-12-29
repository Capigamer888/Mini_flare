"""Pruebas unitarias para `vfxcli/roblox/uploader.py` y el flujo `vfxcli upload` (sin red real)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from PIL import Image

from vfxcli.cli import main
from vfxcli.generators.meshes import generate as generate_mesh
from vfxcli.manifest import MeshEntry, TextureEntry, load_manifest, save_manifest
from vfxcli.roblox.uploader import (
    OPEN_CLOUD_CREATE_ASSET_URL,
    RobloxAuthError,
    RobloxConfig,
    RobloxConfigError,
    RobloxOperationError,
    RobloxRateLimitError,
    load_roblox_config,
    prepare_upload_payload,
    upload_asset,
)


def _mock_response(
    status_code: int = 200,
    json_data: dict | None = None,
    text: str = "",
    headers: dict[str, str] | None = None,
) -> mock.Mock:
    resp = mock.Mock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.text = text if text else (json.dumps(json_data) if json_data is not None else "")
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON body")
    return resp


class TestRobloxUploader(unittest.TestCase):
    """Verifica payloads multipart, conversión .obj -> .glb, polling, errores y caché de hash."""

    def test_upload_png_multipart_payload_and_polling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "spark_sheet.png"
            Image.new("RGBA", (32, 32), (255, 255, 255, 180)).save(png_path, format="PNG")
            expected_bytes = png_path.read_bytes()

            asset = TextureEntry(
                name="spark_sheet",
                generator="textures",
                kind="flipbook",
                params={"pattern": "energy_burst", "grid": 4},
            )
            cfg = RobloxConfig(api_key="test-secret-key", creator_id="1234567", creator_type="user")

            post_resp = _mock_response(200, {"path": "operations/op-png-1", "done": False})
            poll_pending = _mock_response(200, {"path": "operations/op-png-1", "done": False})
            poll_done = _mock_response(
                200,
                {
                    "path": "operations/op-png-1",
                    "done": True,
                    "response": {"assetId": "987654321"},
                },
            )

            sleeps: list[float] = []
            with (
                mock.patch("requests.post", return_value=post_resp) as mock_post,
                mock.patch("requests.get", side_effect=[poll_pending, poll_done]) as mock_get,
            ):
                asset_id = upload_asset(
                    asset,
                    png_path,
                    config=cfg,
                    poll_interval=0.5,
                    sleep_fn=sleeps.append,
                )

            self.assertEqual(asset_id, "rbxassetid://987654321")
            mock_post.assert_called_once()
            post_args, post_kwargs = mock_post.call_args
            self.assertEqual(post_args[0], OPEN_CLOUD_CREATE_ASSET_URL)
            self.assertEqual(post_kwargs["headers"]["x-api-key"], "test-secret-key")

            files = post_kwargs["files"]
            req_name, req_json_str, req_mime = files["request"]
            self.assertIsNone(req_name)
            self.assertEqual(req_mime, "application/json")
            req_meta = json.loads(req_json_str)
            self.assertEqual(req_meta["assetType"], "Decal")
            self.assertEqual(req_meta["displayName"], "spark_sheet")
            self.assertEqual(req_meta["creationContext"]["creator"], {"userId": "1234567"})

            file_name, file_bytes, file_mime = files["fileContent"]
            self.assertEqual(file_name, "spark_sheet.png")
            self.assertEqual(file_mime, "image/png")
            self.assertEqual(file_bytes, expected_bytes)

            self.assertEqual(mock_get.call_count, 2)
            self.assertEqual(
                mock_get.call_args_list[0].args[0],
                "https://apis.roblox.com/assets/v1/operations/op-png-1",
            )
            self.assertEqual(len(sleeps), 2)
            self.assertGreater(sleeps[1], sleeps[0])

    def test_upload_obj_converts_to_glb_in_memory_and_reads_dotenv_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            obj_path = tmp_dir / "slash_arc.obj"
            generate_mesh({"shape": "slash_arc", "segments": 8}, obj_path)

            env_file = tmp_dir / ".env"
            env_file.write_text(
                'ROBLOX_API_KEY="dotenv-key"\n'
                "ROBLOX_CREATOR_ID=998877\n"
                "ROBLOX_CREATOR_TYPE=group\n",
                encoding="utf-8",
            )

            asset = MeshEntry(name="slash_arc", generator="meshes", params={"shape": "slash_arc"})
            post_done = _mock_response(
                200,
                {"path": "operations/op-obj-1", "done": True, "response": {"assetId": "555111222"}},
            )

            with (
                mock.patch.dict("os.environ", {}, clear=True),
                mock.patch("requests.post", return_value=post_done) as mock_post,
            ):
                asset_id = upload_asset(asset, obj_path, env_file=env_file)

            self.assertEqual(asset_id, "rbxassetid://555111222")
            _, post_kwargs = mock_post.call_args
            self.assertEqual(post_kwargs["headers"]["x-api-key"], "dotenv-key")

            req_meta = json.loads(post_kwargs["files"]["request"][1])
            self.assertEqual(req_meta["assetType"], "Model")
            self.assertEqual(req_meta["creationContext"]["creator"], {"groupId": "998877"})

            file_name, file_bytes, file_mime = post_kwargs["files"]["fileContent"]
            self.assertEqual(file_name, "slash_arc.glb")
            self.assertEqual(file_mime, "model/gltf-binary")
            self.assertTrue(file_bytes.startswith(b"glTF"))
            self.assertGreater(len(file_bytes), 100)

    def test_prepare_upload_payload_supports_glb_and_fbx_directly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "direct.glb"
            fbx_path = Path(tmp) / "direct.fbx"
            glb_path.write_bytes(b"glTF-dummy")
            fbx_path.write_bytes(b"Kaydara FBX Binary")

            glb_payload = prepare_upload_payload(glb_path)
            self.assertEqual(glb_payload.asset_type, "Model")
            self.assertEqual(glb_payload.content_type, "model/gltf-binary")
            self.assertEqual(glb_payload.content, b"glTF-dummy")

            fbx_payload = prepare_upload_payload(fbx_path)
            self.assertEqual(fbx_payload.asset_type, "Model")
            self.assertEqual(fbx_payload.content_type, "model/fbx")
            self.assertEqual(fbx_payload.content, b"Kaydara FBX Binary")

    def test_missing_api_key_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = Path(tmp) / ".env"
            with self.assertRaises(RobloxConfigError) as ctx:
                load_roblox_config(env={}, env_file=missing_env)
            self.assertIn("ROBLOX_API_KEY", str(ctx.exception))

            png_path = Path(tmp) / "tex.png"
            Image.new("RGBA", (8, 8)).save(png_path, format="PNG")
            asset = TextureEntry(name="tex", generator="textures")
            with mock.patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(RobloxConfigError):
                    upload_asset(asset, png_path, env_file=missing_env)

    def test_http_auth_error_rate_limit_retry_and_operation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "burst.png"
            Image.new("RGBA", (8, 8)).save(png_path, format="PNG")
            asset = TextureEntry(name="burst", generator="textures")
            cfg = RobloxConfig(api_key="bad-key", creator_id="100")

            # 401 -> RobloxAuthError inmediato.
            with mock.patch("requests.post", return_value=_mock_response(401, {"message": "Invalid API Key"})):
                with self.assertRaises(RobloxAuthError):
                    upload_asset(asset, png_path, config=cfg)

            # 429 -> reintenta usando Retry-After y completa si el siguiente responde 200.
            rate_resp = _mock_response(429, {"message": "Too many requests"}, headers={"Retry-After": "0.2"})
            ok_resp = _mock_response(200, {"done": True, "response": {"assetId": "777"}})
            sleeps: list[float] = []
            with mock.patch("requests.post", side_effect=[rate_resp, ok_resp]) as mock_post:
                result = upload_asset(asset, png_path, config=cfg, max_retries=2, sleep_fn=sleeps.append)
            self.assertEqual(result, "rbxassetid://777")
            self.assertEqual(mock_post.call_count, 2)
            self.assertEqual(sleeps, [0.2])

            # 429 persistente -> RobloxRateLimitError.
            with mock.patch("requests.post", return_value=rate_resp):
                with self.assertRaises(RobloxRateLimitError):
                    upload_asset(asset, png_path, config=cfg, max_retries=1, sleep_fn=lambda _: None)

            # Operación con error interno -> RobloxOperationError.
            op_err = _mock_response(
                200,
                {"done": True, "error": {"code": 3, "message": "Asset rejected by moderation"}},
            )
            with mock.patch("requests.post", return_value=op_err):
                with self.assertRaises(RobloxOperationError) as err_ctx:
                    upload_asset(asset, png_path, config=cfg)
            self.assertIn("moderation", str(err_ctx.exception))

    def test_cli_upload_persists_hash_skips_unchanged_and_supports_dry_run_only_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "solar_flare", "--dir", str(base)]), 0)

            manifest = load_manifest("solar_flare", base_dir=base)
            manifest.add_mesh(MeshEntry(name="arc_mesh", generator="meshes", params={"shape": "slash_arc", "segments": 10}))
            manifest.add_texture(
                TextureEntry(
                    name="burst_tex",
                    generator="textures",
                    kind="flipbook",
                    params={"pattern": "energy_burst", "size": 64, "grid": 4},
                )
            )
            save_manifest(manifest, base_dir=base)

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["bake", "solar_flare", "--dir", str(base)]), 0)

            uploaded_calls: list[str] = []

            def fake_upload(asset, _file_path):
                uploaded_calls.append(asset.name)
                return f"rbxassetid://{1000 + len(uploaded_calls)}"

            with mock.patch("vfxcli.roblox.uploader.upload_asset", side_effect=fake_upload):
                # 1) --dry-run no sube nada.
                dry_out = io.StringIO()
                with contextlib.redirect_stdout(dry_out):
                    self.assertEqual(main(["upload", "solar_flare", "--dry-run", "--dir", str(base)]), 0)
                self.assertIn("[dry-run]", dry_out.getvalue())
                self.assertEqual(uploaded_calls, [])

                # 2) --only arc_mesh sube únicamente la malla y persiste asset_id + uploaded_hash.
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        main(["upload", "solar_flare", "--only", "arc_mesh", "--dir", str(base)]),
                        0,
                    )
                self.assertEqual(uploaded_calls, ["arc_mesh"])

                after_only = load_manifest("solar_flare", base_dir=base)
                arc = after_only.get_asset("arc_mesh")
                self.assertEqual(arc.asset_id, "rbxassetid://1001")
                self.assertEqual(arc.uploaded_hash, arc.generator_hash)
                self.assertIsNone(after_only.get_asset("burst_tex").asset_id)

                # 3) upload completo salta arc_mesh (hash sin cambios) y sube solo burst_tex.
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["upload", "solar_flare", "--dir", str(base)]), 0)
                self.assertEqual(uploaded_calls, ["arc_mesh", "burst_tex"])

                # 4) Segundo upload completo no sube nada porque todos los hashes coinciden.
                skip_out = io.StringIO()
                with contextlib.redirect_stdout(skip_out):
                    self.assertEqual(main(["upload", "solar_flare", "--dir", str(base)]), 0)
                self.assertEqual(uploaded_calls, ["arc_mesh", "burst_tex"])
                self.assertIn("No hay assets nuevos o modificados", skip_out.getvalue())

                # 5) --force vuelve a subir el asset seleccionado aunque no cambiara el hash.
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        main(["upload", "solar_flare", "--only", "arc_mesh", "--force", "--dir", str(base)]),
                        0,
                    )
                self.assertEqual(uploaded_calls, ["arc_mesh", "burst_tex", "arc_mesh"])


if __name__ == "__main__":
    unittest.main()
