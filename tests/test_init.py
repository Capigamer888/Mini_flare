"""Pruebas unitarias para el subcomando `vfxcli init` y flujos básicos de CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from vfxcli.cli import main
from vfxcli.manifest import MeshEntry, TextureEntry, load_manifest, save_manifest


class TestCliInit(unittest.TestCase):
    """Verifica el comportamiento del comando `vfxcli init` y su integración con manifest.json."""

    def test_init_creates_effect_directory_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = main(["init", "fireball", "--dir", str(base)])

            self.assertEqual(exit_code, 0)
            effect_dir = base / "effects" / "fireball"
            manifest_path = effect_dir / "manifest.json"

            self.assertTrue(effect_dir.is_dir())
            self.assertTrue((effect_dir / "meshes").is_dir())
            self.assertTrue((effect_dir / "textures").is_dir())
            self.assertTrue((effect_dir / "luau").is_dir())
            self.assertTrue(manifest_path.is_file())

            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["name"], "fireball")
            self.assertEqual(raw["version"], "0.1.0")
            self.assertEqual(raw["meshes"], [])
            self.assertEqual(raw["textures"], [])

    def test_init_with_examples_and_custom_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = main(
                    [
                        "init",
                        "ice_nova",
                        "--effect-version",
                        "0.2.0",
                        "--with-examples",
                        "--dir",
                        str(base),
                    ]
                )

            self.assertEqual(exit_code, 0)
            manifest = load_manifest("ice_nova", base_dir=base)
            self.assertEqual(manifest.name, "ice_nova")
            self.assertEqual(manifest.version, "0.2.0")
            self.assertEqual(len(manifest.meshes), 1)
            self.assertEqual(len(manifest.textures), 1)
            self.assertEqual(manifest.textures[0].kind, "flipbook")
            self.assertIsNone(manifest.meshes[0].asset_id)
            self.assertIsNone(manifest.meshes[0].generator_hash)

    def test_init_refuses_overwrite_without_force_and_allows_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "lightning", "--dir", str(base)]), 0)

            manifest = load_manifest("lightning", base_dir=base)
            manifest.add_mesh(MeshEntry(name="bolt", generator="bolt_mesh", params={"jagged": 5}))
            save_manifest(manifest, base_dir=base)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                exit_code = main(["init", "lightning", "--dir", str(base)])
            self.assertEqual(exit_code, 1)
            self.assertIn("ya existe", stderr.getvalue())
            # El manifiesto existente debe seguir intacto.
            self.assertEqual(len(load_manifest("lightning", base_dir=base).meshes), 1)

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code_force = main(["init", "lightning", "--force", "--dir", str(base)])
            self.assertEqual(exit_code_force, 0)
            self.assertEqual(load_manifest("lightning", base_dir=base).meshes, [])

    def test_init_rejects_invalid_effect_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                exit_code = main(["init", "../invalid", "--dir", str(base)])

            self.assertEqual(exit_code, 1)
            self.assertIn("inválido", stderr.getvalue())

    def test_bake_only_regenerates_single_asset_without_touching_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "slash", "--dir", str(base)]), 0)

            manifest = load_manifest("slash", base_dir=base)
            manifest.add_mesh(MeshEntry(name="blade_mesh", generator="fake_mesh", params={"scale": 2}))
            manifest.add_texture(
                TextureEntry(name="trail_tex", generator="fake_tex", kind="texture", params={"size": 256})
            )
            save_manifest(manifest, base_dir=base)

            untouched_file = base / "effects" / "slash" / "meshes" / "blade_mesh.obj"
            untouched_file.write_text("original-mesh-content", encoding="utf-8")

            called_for: list[str] = []

            def fake_resolve(generator_name: str):
                def _generate(params: dict, output_path: Path) -> None:
                    called_for.append(generator_name)
                    output_path.write_text(f"baked:{generator_name}:{params}", encoding="utf-8")

                return _generate, f"src:{generator_name}"

            with mock.patch("vfxcli.cli.resolve_generator", side_effect=fake_resolve):
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = main(["bake", "slash", "--only", "trail_tex", "--dir", str(base)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(called_for, ["fake_tex"])
            # La malla no seleccionada no fue modificada ni en disco ni en manifest.json.
            self.assertEqual(untouched_file.read_text(encoding="utf-8"), "original-mesh-content")
            updated = load_manifest("slash", base_dir=base)
            self.assertIsNone(updated.get_asset("blade_mesh").generator_hash)
            self.assertIsNotNone(updated.get_asset("trail_tex").generator_hash)
            self.assertTrue((base / "effects" / "slash" / "textures" / "trail_tex.png").is_file())


if __name__ == "__main__":
    unittest.main()
