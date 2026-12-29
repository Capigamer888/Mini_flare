"""Pruebas unitarias para los generadores de flipbooks y texturas en `vfxcli/generators/textures.py`."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from vfxcli.generators.textures import PATTERN_GENERATORS, build_texture, generate
from vfxcli.manifest import MeshEntry, TextureEntry, load_manifest, save_manifest


def _extract_cell(rgba: np.ndarray, grid: int, frame_index: int) -> np.ndarray:
    """Extrae el cuadro `frame_index` (en orden fila-mayor) de una hoja `grid x grid`."""
    cell_size = rgba.shape[0] // grid
    row, col = divmod(frame_index, grid)
    return rgba[row * cell_size : (row + 1) * cell_size, col * cell_size : (col + 1) * cell_size]


class TestTextureGenerators(unittest.TestCase):
    """Verifica formato RGBA, dimensiones, transparencia, evolución por cuadros y CLI bake --only."""

    def test_default_resolution_is_1024_rgba_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "default_burst.png"
            result = generate({"pattern": "energy_burst"}, out_path)
            self.assertEqual(result, out_path)
            self.assertTrue(out_path.is_file())

            with Image.open(out_path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual(img.mode, "RGBA")
                self.assertEqual(img.size, (1024, 1024))

    def test_all_four_patterns_flipbook_4x4_have_clean_borders_and_real_evolution(self) -> None:
        expected = {"evolving_slash", "energy_burst", "crack_spread", "wispy_trail"}
        self.assertEqual(set(PATTERN_GENERATORS.keys()), expected)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            size = 256
            grid = 4

            for pattern in sorted(expected):
                with self.subTest(pattern=pattern):
                    out_path = tmp_dir / f"{pattern}.png"
                    generate({"pattern": pattern, "size": size, "grid": grid, "seed": 42}, out_path)

                    with Image.open(out_path) as img:
                        self.assertEqual(img.format, "PNG")
                        self.assertEqual(img.mode, "RGBA")
                        self.assertEqual(img.size, (size, size))
                        arr = np.asarray(img)

                    # Modo tintable por defecto: R == G == B (luminancia blanca/gris).
                    self.assertTrue(np.array_equal(arr[..., 0], arr[..., 1]))
                    self.assertTrue(np.array_equal(arr[..., 1], arr[..., 2]))

                    # Verifica borde transparente (alfa 0) en TODAS las celdas para evitar sangrado.
                    for idx in range(grid * grid):
                        cell_a = _extract_cell(arr, grid, idx)[..., 3]
                        self.assertEqual(int(cell_a[0, :].max()), 0)
                        self.assertEqual(int(cell_a[-1, :].max()), 0)
                        self.assertEqual(int(cell_a[:, 0].max()), 0)
                        self.assertEqual(int(cell_a[:, -1].max()), 0)

                    # Evolución medible entre el primer cuadro, el cuadro medio y el último.
                    f_first = _extract_cell(arr, grid, 0)[..., 3].astype(np.float32) / 255.0
                    f_mid = _extract_cell(arr, grid, (grid * grid) // 2)[..., 3].astype(np.float32) / 255.0
                    f_last = _extract_cell(arr, grid, grid * grid - 1)[..., 3].astype(np.float32) / 255.0

                    self.assertGreater(float(f_first.max()), 0.25)
                    self.assertGreater(float(f_mid.max()), 0.40)
                    self.assertGreater(float(f_last.max()), 0.05)

                    diff_first_mid = float(np.abs(f_first - f_mid).mean())
                    diff_mid_last = float(np.abs(f_mid - f_last).mean())
                    diff_first_last = float(np.abs(f_first - f_last).mean())

                    self.assertGreater(diff_first_mid, 0.015)
                    self.assertGreater(diff_mid_last, 0.015)
                    self.assertGreater(diff_first_last, 0.010)

                    # Verifica que no sea simplemente la misma imagen atenuada (diferencia tras normalizar).
                    norm_first = f_first / max(float(f_first.max()), 1e-5)
                    norm_mid = f_mid / max(float(f_mid.max()), 1e-5)
                    self.assertGreater(float(np.abs(norm_first - norm_mid).mean()), 0.02)

    def test_grid_8x8_and_list_grid_format(self) -> None:
        img = build_texture({"pattern": "energy_burst", "size": 512, "grid": 8, "seed": 7})
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.size, (512, 512))
        arr = np.asarray(img)

        # El primer cuadro debe tener núcleo sólido central y un cuadro tardío centro hueco.
        cell0 = _extract_cell(arr, 8, 0)[..., 3]
        cell_late = _extract_cell(arr, 8, 48)[..., 3]
        c = cell0.shape[0] // 2
        self.assertGreater(int(cell0[c - 2 : c + 2, c - 2 : c + 2].mean()), 150)
        self.assertLess(int(cell_late[c - 2 : c + 2, c - 2 : c + 2].mean()), 20)

        # También acepta formato lista [4, 4] como en manifest.json.
        img_list = build_texture({"pattern": "crack_spread", "size": 256, "grid": [4, 4], "seed": 7})
        self.assertEqual(img_list.size, (256, 256))

    def test_wispy_trail_grid_1_is_horizontally_seamless_and_transparent_top_bottom(self) -> None:
        img = build_texture({"pattern": "wispy_trail", "size": 256, "grid": 1, "seed": 99})
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.size, (256, 256))
        arr = np.asarray(img)
        alpha = arr[..., 3]

        # Bordes superior e inferior completamente transparentes; contenido central visible.
        self.assertEqual(int(alpha[0, :].max()), 0)
        self.assertEqual(int(alpha[-1, :].max()), 0)
        self.assertGreater(int(alpha[96:160, :].max()), 180)

        # Continuidad horizontal sin costura: la diferencia entre col 0 y col -1 es comparable a col 0 vs col 1.
        seam_diff = float(np.abs(alpha[:, 0].astype(np.float32) - alpha[:, -1].astype(np.float32)).mean())
        adj_diff = float(np.abs(alpha[:, 0].astype(np.float32) - alpha[:, 1].astype(np.float32)).mean())
        self.assertLess(seam_diff, max(8.0, adj_diff * 2.5))

    def test_colored_mode_transitions_from_primary_to_secondary_across_frames(self) -> None:
        img = build_texture(
            {
                "pattern": "energy_burst",
                "size": 256,
                "grid": 4,
                "color_mode": "colored",
                "primary_color": "#00FF66",
                "secondary_color": [255, 20, 20],
                "seed": 11,
            }
        )
        arr = np.asarray(img)

        first = _extract_cell(arr, 4, 0)
        late = _extract_cell(arr, 4, 13)

        first_vis = first[first[..., 3] > 30]
        late_vis = late[late[..., 3] > 20]
        self.assertGreater(len(first_vis), 20)
        self.assertGreater(len(late_vis), 20)

        # En el primer cuadro domina el verde (primary_color); hacia el final domina el rojo (secondary_color).
        self.assertGreater(float(first_vis[:, 1].mean()), float(first_vis[:, 0].mean()))
        self.assertGreater(float(late_vis[:, 0].mean()), float(late_vis[:, 1].mean()))

    def test_seed_determinism_and_variation(self) -> None:
        img_a = build_texture({"pattern": "crack_spread", "size": 256, "grid": 4, "seed": 555})
        img_b = build_texture({"pattern": "crack_spread", "size": 256, "grid": 4, "seed": 555})
        img_other = build_texture({"pattern": "crack_spread", "size": 256, "grid": 4, "seed": 999})

        arr_a = np.asarray(img_a)
        arr_b = np.asarray(img_b)
        arr_other = np.asarray(img_other)

        self.assertTrue(np.array_equal(arr_a, arr_b))
        self.assertFalse(np.array_equal(arr_a, arr_other))

    def test_invalid_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_texture({})
        with self.assertRaises(ValueError):
            build_texture({"pattern": "desconocido"})
        with self.assertRaises(ValueError):
            build_texture({"pattern": "energy_burst", "grid": 3})
        with self.assertRaises(ValueError):
            build_texture({"pattern": "energy_burst", "size": 250, "grid": 4})
        with self.assertRaises(ValueError):
            build_texture({"pattern": "energy_burst", "color_mode": "invalid"})
        with self.assertRaises(ValueError):
            build_texture({"pattern": "energy_burst", "color_mode": "colored", "primary_color": "#ZZZ"})

    def test_cli_bake_only_texture_isolates_other_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            init_proc = subprocess.run(
                [sys.executable, "-m", "vfxcli", "init", "magma_strike", "--dir", str(base)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(init_proc.returncode, 0, msg=init_proc.stderr)

            manifest = load_manifest("magma_strike", base_dir=base)
            manifest.add_mesh(
                MeshEntry(
                    name="arc_mesh",
                    generator="meshes",
                    params={"shape": "slash_arc", "segments": 16},
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="slash_sheet",
                    generator="textures",
                    kind="flipbook",
                    params={
                        "pattern": "evolving_slash",
                        "size": 256,
                        "grid": 4,
                        "color_mode": "colored",
                        "primary_color": "#FFE066",
                        "secondary_color": "#CC2900",
                        "seed": 21,
                    },
                )
            )
            manifest.add_texture(
                TextureEntry(
                    name="beam_trail",
                    generator="textures",
                    kind="texture",
                    params={"pattern": "wispy_trail", "size": 256, "grid": 1, "seed": 21},
                )
            )
            save_manifest(manifest, base_dir=base)

            # Ejecuta `bake --only slash_sheet`: solo debe generar esa textura.
            bake_only = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vfxcli",
                    "bake",
                    "magma_strike",
                    "--only",
                    "slash_sheet",
                    "--dir",
                    str(base),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bake_only.returncode, 0, msg=bake_only.stderr)
            self.assertEqual(bake_only.stderr.strip(), "")

            slash_png = base / "effects" / "magma_strike" / "textures" / "slash_sheet.png"
            trail_png = base / "effects" / "magma_strike" / "textures" / "beam_trail.png"
            mesh_obj = base / "effects" / "magma_strike" / "meshes" / "arc_mesh.obj"

            self.assertTrue(slash_png.is_file())
            self.assertFalse(trail_png.is_file())
            self.assertFalse(mesh_obj.is_file())

            with Image.open(slash_png) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual(img.mode, "RGBA")
                self.assertEqual(img.size, (256, 256))

            updated = load_manifest("magma_strike", base_dir=base)
            self.assertIsNotNone(updated.get_asset("slash_sheet").generator_hash)
            self.assertIsNone(updated.get_asset("beam_trail").generator_hash)
            self.assertIsNone(updated.get_asset("arc_mesh").generator_hash)


if __name__ == "__main__":
    unittest.main()
