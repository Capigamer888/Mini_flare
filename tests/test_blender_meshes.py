"""Pruebas unitarias para `vfxcli/generators/blender_meshes.py` y los scripts `bpy` (sin Blender instalado)."""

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

from vfxcli.cli import main
from vfxcli.generators.blender_meshes import (
    BLENDER_SCRIPTS_DIR,
    SHAPE_SCRIPTS,
    BlenderExecutionError,
    BlenderNotFoundError,
    generate,
    resolve_blender_executable,
)
from vfxcli.manifest import (
    InvalidManifestError,
    MeshEntry,
    TextureEntry,
    load_manifest,
    save_manifest,
)


def _create_fake_blender(directory: Path, name: str = "blender.exe") -> Path:
    fake_bin = directory / name
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    return fake_bin


class TestBlenderMeshes(unittest.TestCase):
    """Verifica resolución de Blender, invocación headless, sintaxis `bpy` y `bake --only`."""

    def test_resolve_blender_executable_env_dotenv_path_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_blender = _create_fake_blender(tmp_dir, "blender_env.exe")
            dotenv_blender = _create_fake_blender(tmp_dir, "blender_dotenv.exe")
            env_file = tmp_dir / ".env"
            env_file.write_text(f'BLENDER_PATH="{dotenv_blender}"\n', encoding="utf-8")

            # 1) Variable de entorno tiene prioridad sobre .env.
            resolved_env = resolve_blender_executable(
                env={"BLENDER_PATH": str(env_blender)},
                env_file=env_file,
            )
            self.assertEqual(Path(resolved_env), env_blender)

            # 2) Si no está en env, lee BLENDER_PATH desde .env.
            resolved_dotenv = resolve_blender_executable(env={}, env_file=env_file)
            self.assertEqual(Path(resolved_dotenv), dotenv_blender)

            # 3) Si BLENDER_PATH no existe, usa shutil.which("blender").
            missing_env_file = tmp_dir / "missing.env"
            with mock.patch("shutil.which", return_value="/usr/bin/blender"):
                resolved_path = resolve_blender_executable(env={}, env_file=missing_env_file)
            self.assertEqual(resolved_path, "/usr/bin/blender")

            # 4) Si no existe ni en BLENDER_PATH ni en PATH -> BlenderNotFoundError claro.
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaises(BlenderNotFoundError) as ctx:
                    resolve_blender_executable(env={}, env_file=missing_env_file)
            self.assertIn("BLENDER_PATH", str(ctx.exception))
            self.assertIn("remoto", str(ctx.exception).lower())

            # 5) BLENDER_PATH apuntando a ruta inexistente -> BlenderNotFoundError claro.
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaises(BlenderNotFoundError) as bad_ctx:
                    resolve_blender_executable(
                        env={"BLENDER_PATH": str(tmp_dir / "no_existe_blender.exe")},
                        env_file=missing_env_file,
                    )
            self.assertIn("BLENDER_PATH", str(bad_ctx.exception))

    def test_generate_invokes_headless_command_and_passes_temp_json_for_all_three_shapes(self) -> None:
        shape_cases = {
            "organic_tendrils": {
                "shape": "organic_tendrils",
                "count": 6,
                "length": 7.5,
                "thickness": 0.3,
                "twist": 2.5,
                "curl": 0.9,
                "seed": 101,
                "max_triangles": 6000,
            },
            "sculpted_spike_cluster": {
                "shape": "sculpted_spike_cluster",
                "count": 10,
                "radius": 2.8,
                "height": 4.5,
                "roughness": 0.4,
                "seed": 202,
                "max_triangles": 7500,
            },
            "cloth_ribbon": {
                "shape": "cloth_ribbon",
                "length": 9.0,
                "width": 2.4,
                "waves": 4,
                "frame": 18,
                "tear_amount": 0.35,
                "seed": 303,
                "max_triangles": 7000,
            },
            "victorian_briefcase": {
                "shape": "victorian_briefcase",
                "part": "base",
                "target_size_studs": 3.4,
                "max_triangles": 6000,
            },
            "puppet_crossbar": {
                "shape": "puppet_crossbar",
                "target_size_studs": 34.0,
                "max_triangles": 4800,
            },
        }
        self.assertEqual(set(SHAPE_SCRIPTS.keys()), set(shape_cases.keys()))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_blender = _create_fake_blender(tmp_dir)

            for shape, params in shape_cases.items():
                with self.subTest(shape=shape):
                    output_glb = tmp_dir / f"{shape}.glb"
                    captured: dict[str, object] = {}

                    def fake_run(cmd, **kwargs):
                        captured["cmd"] = cmd
                        captured["kwargs"] = kwargs
                        cfg_path = Path(cmd[-1])
                        captured["cfg_exists_during_run"] = cfg_path.is_file()
                        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                        captured["cfg_data"] = cfg_data
                        # Simula la exportación .glb realizada por Blender.
                        Path(cfg_data["output_path"]).write_bytes(b"glTF\x02\x00\x00\x00mock-glb")
                        return subprocess.CompletedProcess(cmd, 0, stdout="Blender OK", stderr="")

                    with mock.patch("subprocess.run", side_effect=fake_run) as mock_run:
                        result = generate(
                            params,
                            output_glb,
                            env={"BLENDER_PATH": str(fake_blender)},
                            env_file=tmp_dir / "none.env",
                        )

                    mock_run.assert_called_once()
                    self.assertEqual(result, output_glb.resolve())
                    self.assertTrue(output_glb.is_file())
                    self.assertGreater(output_glb.stat().st_size, 0)

                    cmd = captured["cmd"]
                    assert isinstance(cmd, list)
                    self.assertEqual(cmd[0], str(fake_blender))
                    self.assertEqual(cmd[1], "--background")
                    self.assertEqual(cmd[2], "--factory-startup")
                    self.assertEqual(cmd[3], "--python")
                    self.assertEqual(Path(cmd[4]), BLENDER_SCRIPTS_DIR / SHAPE_SCRIPTS[shape])
                    self.assertEqual(cmd[5], "--")
                    self.assertTrue(captured["cfg_exists_during_run"])
                    # El archivo temporal debe limpiarse al finalizar generate().
                    self.assertFalse(Path(cmd[6]).exists())

                    kwargs = captured["kwargs"]
                    assert isinstance(kwargs, dict)
                    self.assertTrue(kwargs["capture_output"])
                    self.assertTrue(kwargs["text"])
                    self.assertGreater(kwargs["timeout"], 0)

                    cfg_data = captured["cfg_data"]
                    assert isinstance(cfg_data, dict)
                    self.assertEqual(cfg_data["shape"], shape)
                    self.assertEqual(Path(cfg_data["output_path"]), output_glb.resolve())
                    self.assertEqual(cfg_data["params"], params)

    def test_generate_reports_blender_errors_missing_or_empty_glb_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_blender = _create_fake_blender(tmp_dir)
            env = {"BLENDER_PATH": str(fake_blender)}
            no_env = tmp_dir / "none.env"

            # Shape inválido -> ValueError.
            with self.assertRaises(ValueError):
                generate({"shape": "unknown_organic"}, tmp_dir / "out.glb", env=env, env_file=no_env)

            # Código de salida != 0 -> BlenderExecutionError con stderr relevante.
            fail_proc = subprocess.CompletedProcess([], 1, stdout="", stderr="Traceback: bpy error detail")
            with mock.patch("subprocess.run", return_value=fail_proc):
                with self.assertRaises(BlenderExecutionError) as err_ctx:
                    generate({"shape": "organic_tendrils"}, tmp_dir / "fail.glb", env=env, env_file=no_env)
            self.assertIn("bpy error detail", str(err_ctx.exception))

            # Salida 0 pero archivo no creado -> BlenderExecutionError.
            ok_no_file = subprocess.CompletedProcess([], 0, stdout="done", stderr="")
            with mock.patch("subprocess.run", return_value=ok_no_file):
                with self.assertRaises(BlenderExecutionError):
                    generate({"shape": "cloth_ribbon"}, tmp_dir / "missing.glb", env=env, env_file=no_env)

            # Salida 0 pero archivo vacío (0 bytes) -> BlenderExecutionError.
            empty_out = tmp_dir / "empty.glb"

            def write_empty(cmd, **_kwargs):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                Path(cfg["output_path"]).write_bytes(b"")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("subprocess.run", side_effect=write_empty):
                with self.assertRaises(BlenderExecutionError):
                    generate({"shape": "cloth_ribbon"}, empty_out, env=env, env_file=no_env)

            # Timeout -> BlenderExecutionError.
            with mock.patch(
                "subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd=["blender"], timeout=5.0),
            ):
                with self.assertRaises(BlenderExecutionError) as to_ctx:
                    generate(
                        {"shape": "sculpted_spike_cluster"},
                        tmp_dir / "timeout.glb",
                        timeout=5.0,
                        env=env,
                        env_file=no_env,
                    )
            self.assertIn("tiempo límite", str(to_ctx.exception).lower())

    def test_all_four_blender_scripts_have_valid_python_syntax(self) -> None:
        expected_scripts = (
            "roblox_optimizer.py",
            "organic_tendrils.py",
            "sculpted_spike_cluster.py",
            "cloth_ribbon.py",
            "victorian_briefcase.py",
            "puppet_crossbar.py",
        )
        for filename in expected_scripts:
            script_path = BLENDER_SCRIPTS_DIR / filename
            with self.subTest(script=filename):
                self.assertTrue(script_path.is_file(), f"Falta {script_path}")
                source = script_path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(script_path))
                func_names = {
                    node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                }
                if filename == "roblox_optimizer.py":
                    self.assertIn("optimize_and_export", func_names)
                    self.assertIn("decimate_if_needed", func_names)
                    self.assertIn("ensure_uvs", func_names)
                else:
                    self.assertIn("main", func_names)

    def test_manifest_mesh_entry_supports_glb_obj_fbx_and_defaults_glb_for_blender(self) -> None:
        blender_entry = MeshEntry(
            name="void_tendrils",
            generator="blender_meshes",
            params={"shape": "organic_tendrils"},
        )
        self.assertEqual(blender_entry.output, "meshes/void_tendrils.glb")

        obj_entry = MeshEntry(name="arc", generator="meshes", params={"shape": "slash_arc"})
        self.assertEqual(obj_entry.output, "meshes/arc.obj")

        fbx_entry = MeshEntry(name="custom_fbx", generator="blender_meshes", output="meshes/custom_fbx.fbx")
        self.assertEqual(fbx_entry.output, "meshes/custom_fbx.fbx")

        with self.assertRaises(InvalidManifestError):
            MeshEntry(name="bad_ext", generator="blender_meshes", output="meshes/bad_ext.txt")

    def test_end_to_end_cli_bake_only_organic_mesh_with_mocked_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_blender = _create_fake_blender(base)

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "abyss_wrath", "--dir", str(base)]), 0)

            manifest = load_manifest("abyss_wrath", base_dir=base)
            manifest.add_mesh(
                MeshEntry(
                    name="dark_tendrils",
                    generator="blender_meshes",
                    params={
                        "shape": "organic_tendrils",
                        "count": 5,
                        "length": 6.5,
                        "thickness": 0.25,
                        "twist": 2.0,
                        "curl": 0.8,
                        "seed": 77,
                        "max_triangles": 7000,
                    },
                )
            )
            manifest.add_mesh(
                MeshEntry(
                    name="slash_base",
                    generator="meshes",
                    params={"shape": "slash_arc", "segments": 16},
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="burst_tex",
                    generator="textures",
                    kind="flipbook",
                    params={"pattern": "energy_burst", "size": 64, "grid": 4},
                )
            )
            save_manifest(manifest, base_dir=base)

            run_calls: list[list[str]] = []

            def fake_blender_run(cmd, **_kwargs):
                run_calls.append(cmd)
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                Path(cfg["output_path"]).write_bytes(b"glTF\x02\x00\x00\x00tendrils-mesh")
                return subprocess.CompletedProcess(cmd, 0, stdout="Exported GLB", stderr="")

            with (
                mock.patch.dict("os.environ", {"BLENDER_PATH": str(fake_blender)}, clear=False),
                mock.patch("subprocess.run", side_effect=fake_blender_run),
            ):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = main(["bake", "abyss_wrath", "--only", "dark_tendrils", "--dir", str(base)])

            self.assertEqual(code, 0)
            self.assertEqual(len(run_calls), 1)
            self.assertIn("[bake] dark_tendrils", stdout.getvalue())

            glb_path = base / "effects" / "abyss_wrath" / "meshes" / "dark_tendrils.glb"
            self.assertTrue(glb_path.is_file())
            self.assertTrue(glb_path.read_bytes().startswith(b"glTF"))

            # Los demás assets no fueron tocados ni generados.
            self.assertFalse((base / "effects" / "abyss_wrath" / "meshes" / "slash_base.obj").exists())
            self.assertFalse((base / "effects" / "abyss_wrath" / "textures" / "burst_tex.png").exists())

            updated = load_manifest("abyss_wrath", base_dir=base)
            self.assertIsNotNone(updated.get_asset("dark_tendrils").generator_hash)
            self.assertIsNone(updated.get_asset("slash_base").generator_hash)
            self.assertIsNone(updated.get_asset("burst_tex").generator_hash)

            # Segundo `bake --only` sin cambios debe omitir la ejecución de Blender.
            with (
                mock.patch.dict("os.environ", {"BLENDER_PATH": str(fake_blender)}, clear=False),
                mock.patch("subprocess.run", side_effect=AssertionError("No debe invocar Blender si no cambió el hash")),
            ):
                skip_out = io.StringIO()
                with contextlib.redirect_stdout(skip_out):
                    code_skip = main(["bake", "abyss_wrath", "--only", "dark_tendrils", "--dir", str(base)])
            self.assertEqual(code_skip, 0)
            self.assertIn("[skip] dark_tendrils", skip_out.getvalue())

            # Si Blender no existe, la CLI devuelve código 1 con error limpio en stderr.
            with (
                mock.patch.dict("os.environ", {}, clear=True),
                mock.patch("shutil.which", return_value=None),
            ):
                err_out = io.StringIO()
                with contextlib.redirect_stderr(err_out):
                    code_missing = main(
                        ["bake", "abyss_wrath", "--only", "dark_tendrils", "--force", "--dir", str(base)]
                    )
            self.assertEqual(code_missing, 1)
            self.assertIn("BLENDER_PATH", err_out.getvalue())


if __name__ == "__main__":
    unittest.main()
