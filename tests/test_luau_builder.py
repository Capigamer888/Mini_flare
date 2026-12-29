"""Pruebas unitarias para `vfxcli/roblox/luau_builder.py` y el comando `vfxcli build-luau`."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from vfxcli.cli import main
from vfxcli.manifest import MeshEntry, TextureEntry, load_manifest, save_manifest
from vfxcli.roblox.luau_builder import PLACEHOLDER_ASSET_ID


def _strip_lua_comments_and_strings(source: str) -> str:
    """Elimina comentarios de línea `--` y literales `"..."` para verificar balance sintáctico."""
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        out: list[str] = []
        i = 0
        in_string = False
        n = len(line)
        while i < n:
            ch = line[i]
            if in_string:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == "-" and i + 1 < n and line[i + 1] == "-":
                break
            if ch == '"':
                in_string = True
                out.append('""')
                i += 1
                continue
            out.append(ch)
            i += 1
        if in_string:
            raise AssertionError(f"Cadena Luau sin cerrar en línea: {line!r}")
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def _assert_luau_blocks_balanced(testcase: unittest.TestCase, source: str) -> None:
    """Valida que delimitadores `()`, `{}`, `[]` y bloques `function/if/for/while ... end` estén balanceados."""
    stripped = _strip_lua_comments_and_strings(source)

    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {")", "}", "]"}
    stack: list[str] = []
    for ch in stripped:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            testcase.assertTrue(stack, f"Delimitador de cierre inesperado: {ch}")
            testcase.assertEqual(stack.pop(), ch)
    testcase.assertEqual(stack, [], f"Delimitadores sin cerrar: {stack}")

    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped)
    openers = sum(1 for tok in tokens if tok in ("function", "if", "for", "while"))
    closers = sum(1 for tok in tokens if tok == "end")
    testcase.assertEqual(
        openers,
        closers,
        f"Desbalance de bloques Luau: {openers} aperturas vs {closers} 'end'.",
    )


class TestLuauBuilder(unittest.TestCase):
    """Verifica generación de `Main.lua` y `Preview.client.lua` desde `manifest.json`."""

    def test_build_luau_generates_main_and_preview_with_ids_layouts_and_story_method(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "inferno-slash", "--dir", str(base)]), 0)

            manifest = load_manifest("inferno-slash", base_dir=base)
            manifest.add_mesh(
                MeshEntry(
                    name="blade-arc",
                    generator="meshes",
                    params={"shape": "slash_arc", "radius": 3.5},
                    asset_id="rbxassetid://111111",
                )
            )
            manifest.add_mesh(
                MeshEntry(
                    name="pending_dome",
                    generator="meshes",
                    params={"shape": "cracked_dome"},
                    asset_id=None,
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="slash_4x4",
                    generator="textures",
                    kind="flipbook",
                    params={"pattern": "evolving_slash", "grid": 4, "color_mode": "colored"},
                    asset_id="rbxassetid://222222",
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="burst_8x8",
                    generator="textures",
                    kind="flipbook",
                    params={"pattern": "energy_burst", "grid": 8, "color_mode": "tintable"},
                    asset_id="rbxassetid://333333",
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="beam_wisp",
                    generator="textures",
                    kind="texture",
                    params={"pattern": "wispy_trail", "grid": 1},
                    asset_id="rbxassetid://444444",
                )
            )
            save_manifest(manifest, base_dir=base)

            proc = subprocess.run(
                [sys.executable, "-m", "vfxcli", "build-luau", "inferno-slash", "--dir", str(base)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(proc.stderr.strip(), "")

            luau_dir = base / "effects" / "inferno-slash" / "luau"
            main_path = luau_dir / "Main.lua"
            preview_path = luau_dir / "Preview.client.lua"
            self.assertTrue(main_path.is_file())
            self.assertTrue(preview_path.is_file())

            main_src = main_path.read_text(encoding="utf-8")
            preview_src = preview_path.read_text(encoding="utf-8")

            # IDs del manifiesto + placeholder rbxassetid://0 para assets no subidos.
            self.assertIn('["blade-arc"]', main_src)
            self.assertIn('"rbxassetid://111111"', main_src)
            self.assertIn('["pending_dome"]', main_src)
            self.assertIn(f'"{PLACEHOLDER_ASSET_ID}"', main_src)
            self.assertIn('"rbxassetid://222222"', main_src)
            self.assertIn('"rbxassetid://333333"', main_src)
            self.assertIn('"rbxassetid://444444"', main_src)

            # Layouts de flipbook, modos y helpers de ParticleEmitter / Beam / Mesh.
            self.assertIn("Enum.ParticleFlipbookLayout.Grid4x4", main_src)
            self.assertIn("Enum.ParticleFlipbookLayout.Grid8x8", main_src)
            self.assertIn("Enum.ParticleFlipbookLayout.None", main_src)
            self.assertIn("Enum.ParticleFlipbookMode.OneShot", main_src)
            self.assertIn("LightEmission = 1", main_src)
            self.assertIn('Instance.new("ParticleEmitter")', main_src)
            self.assertIn('Instance.new("Beam")', main_src)
            self.assertIn('Instance.new("SpecialMesh")', main_src)

            # Story Method en 4 fases sincronizadas con task.delay + Climax x5 + Debris.
            self.assertIn("Anticipation", main_src)
            self.assertIn("Tension", main_src)
            self.assertIn("Climax", main_src)
            self.assertIn("Aftermath", main_src)
            self.assertGreaterEqual(main_src.count("task.delay("), 4)
            self.assertIn('Instance.new("PointLight")', main_src)
            self.assertIn("FieldOfView", main_src)
            self.assertIn("emitter:Emit(", main_src)
            self.assertIn("Debris:AddItem", main_src)

            # API pública del ModuleScript.
            self.assertIn("function Main.Play(originCFrame, targetCFrame)", main_src)
            self.assertIn("function Main.Cleanup()", main_src)
            self.assertTrue(main_src.rstrip().endswith("return Main"))

            # Preview.client.lua con tecla F, HumanoidRootPart, lookup ReplicatedStorage/VFX y cooldown.
            self.assertIn("UserInputService", preview_src)
            self.assertIn("Enum.KeyCode.F", preview_src)
            self.assertIn("HumanoidRootPart", preview_src)
            self.assertIn('ReplicatedStorage:FindFirstChild("VFX")', preview_src)
            self.assertIn("Main.Play(originCFrame, targetCFrame)", preview_src)
            self.assertIn("Main.Cleanup()", preview_src)
            self.assertIn("COOLDOWN_SECONDS", preview_src)

            # Sintaxis Luau limpia y bloques/delimitadores balanceados.
            _assert_luau_blocks_balanced(self, main_src)
            _assert_luau_blocks_balanced(self, preview_src)

    def test_build_luau_handles_empty_manifest_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "empty_vfx", "--dir", str(base)]), 0)
                self.assertEqual(main(["build-luau", "empty_vfx", "--dir", str(base)]), 0)

            luau_dir = base / "effects" / "empty_vfx" / "luau"
            main_src = (luau_dir / "Main.lua").read_text(encoding="utf-8")
            preview_src = (luau_dir / "Preview.client.lua").read_text(encoding="utf-8")
            self.assertIn("meshes = {},", main_src)
            self.assertIn("textures = {},", main_src)
            _assert_luau_blocks_balanced(self, main_src)
            _assert_luau_blocks_balanced(self, preview_src)


if __name__ == "__main__":
    unittest.main()
