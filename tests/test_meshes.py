"""Pruebas unitarias para los generadores de mallas 3D en `vfxcli/generators/meshes.py`."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import trimesh

from vfxcli.generators.meshes import (
    MAX_TRIANGLES,
    SHAPE_GENERATORS,
    build_mesh,
    generate,
)
from vfxcli.manifest import MeshEntry, load_manifest, save_manifest


def _parse_obj_stats(obj_path: Path) -> dict[str, object]:
    """Inspecciona líneas clave de un archivo `.obj` para verificar vértices, UVs y caras."""
    lines = obj_path.read_text(encoding="utf-8").splitlines()
    v_lines = [line for line in lines if line.startswith("v ")]
    vt_lines = [line for line in lines if line.startswith("vt ")]
    vn_lines = [line for line in lines if line.startswith("vn ")]
    f_lines = [line for line in lines if line.startswith("f ")]
    return {
        "v": v_lines,
        "vt": vt_lines,
        "vn": vn_lines,
        "f": f_lines,
        "lines": lines,
    }


class TestMeshGenerators(unittest.TestCase):
    """Verifica validez geométrica, UVs, conteo de triángulos y flujo CLI de los 5 generadores."""

    def test_all_five_shapes_export_valid_triangulated_obj_with_uvs(self) -> None:
        expected_shapes = {
            "slash_arc",
            "twisted_beam",
            "shockwave_ring",
            "impact_spikes",
            "cracked_dome",
        }
        self.assertEqual(set(SHAPE_GENERATORS.keys()), expected_shapes)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for shape in sorted(expected_shapes):
                with self.subTest(shape=shape):
                    output_path = tmp_dir / f"{shape}.obj"
                    result_path = generate({"shape": shape}, output_path)
                    self.assertEqual(result_path, output_path)
                    self.assertTrue(output_path.is_file())
                    # No debe generar archivos .mtl huérfanos junto al .obj.
                    self.assertEqual(list(tmp_dir.glob("*.mtl")), [])

                    stats = _parse_obj_stats(output_path)
                    self.assertGreater(len(stats["v"]), 0)
                    self.assertEqual(len(stats["vt"]), len(stats["v"]))
                    self.assertEqual(len(stats["vn"]), len(stats["v"]))
                    self.assertGreater(len(stats["f"]), 0)
                    self.assertLess(len(stats["f"]), MAX_TRIANGLES)

                    # Verifica que todas las caras sean triángulos con índices de UV (v/vt/vn).
                    for face_line in stats["f"]:
                        tokens = face_line.split()[1:]
                        self.assertEqual(len(tokens), 3)
                        for token in tokens:
                            parts = token.split("/")
                            self.assertGreaterEqual(len(parts), 2)
                            self.assertTrue(parts[1].isdigit())

                    # Recarga con trimesh para validar la malla exportada.
                    reloaded = trimesh.load(output_path, process=False)
                    self.assertIsInstance(reloaded, trimesh.Trimesh)
                    self.assertGreater(len(reloaded.vertices), 0)
                    self.assertGreater(len(reloaded.faces), 0)
                    self.assertLess(len(reloaded.faces), MAX_TRIANGLES)
                    self.assertEqual(reloaded.faces.shape[1], 3)
                    self.assertTrue(np.isfinite(reloaded.vertices).all())
                    self.assertTrue((reloaded.area_faces > 0).all())

                    uv = reloaded.visual.uv
                    self.assertIsNotNone(uv)
                    self.assertEqual(uv.shape, (len(reloaded.vertices), 2))
                    self.assertTrue(np.isfinite(uv).all())
                    self.assertGreaterEqual(float(uv.min()), 0.0)
                    self.assertLessEqual(float(uv.max()), 1.0)

    def test_slash_arc_parameters_and_curvature(self) -> None:
        flat_mesh = build_mesh(
            {
                "shape": "slash_arc",
                "radius": 4.0,
                "thickness": 1.0,
                "angle_deg": 120.0,
                "curvature": 0.0,
                "segments": 20,
            }
        )
        self.assertEqual(len(flat_mesh.faces), 20 * 4 * 2)
        self.assertTrue(np.allclose(flat_mesh.vertices[:, 1], 0.0))
        radial = np.hypot(flat_mesh.vertices[:, 0], flat_mesh.vertices[:, 2])
        self.assertAlmostEqual(float(radial.max()), 4.0, places=5)
        self.assertGreater(float(flat_mesh.face_normals[:, 1].mean()), 0.9)

        curved_mesh = build_mesh(
            {
                "shape": "slash_arc",
                "radius": 4.0,
                "thickness": 1.0,
                "angle_deg": 120.0,
                "curvature": 0.5,
                "segments": 20,
            }
        )
        self.assertGreater(float(curved_mesh.vertices[:, 1].max()), 0.3)

    def test_twisted_beam_parameters_and_taper(self) -> None:
        mesh = build_mesh(
            {
                "shape": "twisted_beam",
                "length": 12.0,
                "twists": 3.0,
                "radius": 0.8,
                "taper": 0.75,
                "segments": 30,
            }
        )
        self.assertEqual(len(mesh.faces), 30 * 4 * 2)
        self.assertAlmostEqual(float(mesh.vertices[:, 1].min()), 0.0, places=5)
        self.assertAlmostEqual(float(mesh.vertices[:, 1].max()), 12.0, places=5)

        base_mask = np.isclose(mesh.vertices[:, 1], 0.0)
        tip_mask = np.isclose(mesh.vertices[:, 1], 12.0)
        base_r = np.hypot(mesh.vertices[base_mask, 0], mesh.vertices[base_mask, 2]).max()
        tip_r = np.hypot(mesh.vertices[tip_mask, 0], mesh.vertices[tip_mask, 2]).max()
        self.assertAlmostEqual(float(base_r), 0.8, places=4)
        self.assertLess(float(tip_r), float(base_r) * 0.4)

    def test_shockwave_ring_bounds_and_uv_seam(self) -> None:
        mesh = build_mesh(
            {
                "shape": "shockwave_ring",
                "inner_radius": 2.0,
                "outer_radius": 5.0,
                "height": 0.9,
                "segments": 24,
            }
        )
        self.assertEqual(len(mesh.faces), 24 * 4 * 2)
        radial = np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 2])
        self.assertAlmostEqual(float(radial.min()), 2.0, places=5)
        self.assertAlmostEqual(float(radial.max()), 5.0, places=5)
        self.assertAlmostEqual(float(mesh.vertices[:, 1].min()), 0.0, places=5)
        self.assertAlmostEqual(float(mesh.vertices[:, 1].max()), 0.9, places=5)

        # La costura UV (u=0 y u=1) debe compartir exactamente las mismas posiciones 3D.
        n_cols = 24 + 1
        for row in range(5):
            left = mesh.vertices[row * n_cols]
            right = mesh.vertices[row * n_cols + 24]
            self.assertTrue(np.allclose(left, right, atol=1e-12))

    def test_impact_spikes_count_and_seed_determinism(self) -> None:
        params = {
            "shape": "impact_spikes",
            "count": 10,
            "radius": 2.5,
            "min_height": 1.2,
            "max_height": 2.8,
            "seed": 123,
        }
        mesh_a = build_mesh(params)
        mesh_b = build_mesh(params)
        mesh_other = build_mesh({**params, "seed": 999})

        self.assertEqual(len(mesh_a.faces), 10 * 15)
        self.assertTrue(np.array_equal(mesh_a.vertices, mesh_b.vertices))
        self.assertFalse(np.allclose(mesh_a.vertices, mesh_other.vertices))

    def test_cracked_dome_smooth_cracked_and_outward_normals(self) -> None:
        smooth = build_mesh(
            {
                "shape": "cracked_dome",
                "radius": 2.5,
                "subdivisions": 2,
                "noise_strength": 0.0,
                "seed": 7,
            }
        )
        dists = np.linalg.norm(smooth.vertices, axis=1)
        self.assertTrue(np.allclose(dists, 2.5, atol=1e-6))
        self.assertGreaterEqual(float(smooth.vertices[:, 1].min()), -1e-12)

        # Verifica que las normales apunten hacia afuera del domo.
        centroids = smooth.triangles_center
        dots = np.einsum("ij,ij->i", smooth.face_normals, centroids)
        self.assertTrue((dots > 0).all())

        cracked_a = build_mesh(
            {
                "shape": "cracked_dome",
                "radius": 2.5,
                "subdivisions": 2,
                "noise_strength": 0.15,
                "seed": 7,
            }
        )
        cracked_b = build_mesh(
            {
                "shape": "cracked_dome",
                "radius": 2.5,
                "subdivisions": 2,
                "noise_strength": 0.15,
                "seed": 7,
            }
        )
        self.assertTrue(np.array_equal(cracked_a.vertices, cracked_b.vertices))
        self.assertFalse(np.allclose(cracked_a.vertices, smooth.vertices))

    def test_invalid_shape_params_and_triangle_budget_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_mesh({})
        with self.assertRaises(ValueError):
            build_mesh({"shape": "unknown_shape"})
        with self.assertRaises(ValueError):
            build_mesh({"shape": "shockwave_ring", "inner_radius": 4.0, "outer_radius": 2.0})
        with self.assertRaises(ValueError):
            build_mesh({"shape": "twisted_beam", "taper": 1.5})
        with self.assertRaises(ValueError):
            build_mesh({"shape": "impact_spikes", "min_height": 3.0, "max_height": 1.0})
        with self.assertRaises(ValueError):
            build_mesh({"shape": "slash_arc", "segments": 700})  # 5600 tris >= 5000

    def test_end_to_end_cli_bake_and_bake_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            init_proc = subprocess.run(
                [sys.executable, "-m", "vfxcli", "init", "nova_combo", "--dir", str(base)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(init_proc.returncode, 0, msg=init_proc.stderr)

            manifest = load_manifest("nova_combo", base_dir=base)
            manifest.add_mesh(
                MeshEntry(
                    name="main_slash",
                    generator="meshes",
                    params={"shape": "slash_arc", "radius": 3.2, "segments": 24},
                )
            )
            manifest.add_mesh(
                MeshEntry(
                    name="shield_dome",
                    generator="meshes",
                    params={"shape": "cracked_dome", "radius": 2.5, "subdivisions": 2},
                )
            )
            save_manifest(manifest, base_dir=base)

            # 1) bake --only genera únicamente main_slash.obj.
            bake_only = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "vfxcli",
                    "bake",
                    "nova_combo",
                    "--only",
                    "main_slash",
                    "--dir",
                    str(base),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bake_only.returncode, 0, msg=bake_only.stderr)
            self.assertEqual(bake_only.stderr.strip(), "")

            slash_obj = base / "effects" / "nova_combo" / "meshes" / "main_slash.obj"
            dome_obj = base / "effects" / "nova_combo" / "meshes" / "shield_dome.obj"
            self.assertTrue(slash_obj.is_file())
            self.assertFalse(dome_obj.is_file())

            after_only = load_manifest("nova_combo", base_dir=base)
            slash_hash = after_only.get_asset("main_slash").generator_hash
            self.assertIsNotNone(slash_hash)
            self.assertIsNone(after_only.get_asset("shield_dome").generator_hash)

            slash_before_bytes = slash_obj.read_bytes()

            # 2) bake completo genera el faltante y omite main_slash sin cambios.
            bake_all = subprocess.run(
                [sys.executable, "-m", "vfxcli", "bake", "nova_combo", "--dir", str(base)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bake_all.returncode, 0, msg=bake_all.stderr)
            self.assertIn("[skip] main_slash", bake_all.stdout)
            self.assertIn("[bake] shield_dome", bake_all.stdout)
            self.assertTrue(dome_obj.is_file())
            self.assertEqual(slash_obj.read_bytes(), slash_before_bytes)

            after_all = load_manifest("nova_combo", base_dir=base)
            self.assertIsNotNone(after_all.get_asset("shield_dome").generator_hash)
            self.assertGreater(len(_parse_obj_stats(slash_obj)["vt"]), 0)
            self.assertGreater(len(_parse_obj_stats(dome_obj)["vt"]), 0)


if __name__ == "__main__":
    unittest.main()
