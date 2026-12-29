"""Pruebas unitarias para la lectura, escritura y validación de manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from vfxcli.manifest import (
    AssetNotFoundError,
    EffectManifest,
    InvalidManifestError,
    ManifestNotFoundError,
    MeshEntry,
    TextureEntry,
    compute_generator_hash,
    load_manifest,
    save_manifest,
)


class TestManifest(unittest.TestCase):
    """Verifica el esquema, serialización, hashing y selección de assets en manifest.json."""

    def test_roundtrip_save_and_load_preserves_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mesh = MeshEntry(
                name="slash_arc",
                generator="ribbon_mesh",
                params={"segments": 16, "radius": 3.5},
                generator_hash="sha256:abc123",
                asset_id="rbxassetid://111111",
                uploaded_hash="sha256:abc123",
            )
            flipbook = TextureEntry(
                name="ember_flipbook",
                generator="noise_flipbook",
                kind="flipbook",
                params={"size": 512, "frames": 16, "grid": [4, 4]},
                generator_hash="sha256:def456",
                asset_id=None,
            )
            manifest = EffectManifest(
                name="fire_slash",
                version="1.2.0",
                meshes=[mesh],
                textures=[flipbook],
            )

            saved_path = save_manifest(manifest, base_dir=base)
            self.assertEqual(saved_path, base / "effects" / "fire_slash" / "manifest.json")
            self.assertTrue(saved_path.is_file())

            loaded = load_manifest("fire_slash", base_dir=base)
            self.assertEqual(loaded, manifest)
            self.assertEqual(loaded.meshes[0].asset_id, "rbxassetid://111111")
            self.assertEqual(loaded.meshes[0].output, "meshes/slash_arc.obj")
            self.assertEqual(loaded.textures[0].kind, "flipbook")
            self.assertEqual(loaded.textures[0].output, "textures/ember_flipbook.png")

    def test_compute_generator_hash_is_deterministic_and_sensitive(self) -> None:
        hash_a = compute_generator_hash("noise_flipbook", {"size": 512, "frames": 16})
        hash_b = compute_generator_hash("noise_flipbook", {"frames": 16, "size": 512})
        hash_c = compute_generator_hash("noise_flipbook", {"size": 1024, "frames": 16})
        hash_d = compute_generator_hash("other_gen", {"size": 512, "frames": 16})

        self.assertTrue(hash_a.startswith("sha256:"))
        self.assertEqual(hash_a, hash_b)
        self.assertNotEqual(hash_a, hash_c)
        self.assertNotEqual(hash_a, hash_d)

    def test_select_assets_and_only_filter(self) -> None:
        manifest = EffectManifest(
            name="aura_burst",
            meshes=[MeshEntry(name="ring_mesh", generator="torus_mesh", params={"radius": 2.0})],
            textures=[TextureEntry(name="glow_tex", generator="radial_glow", params={"size": 256})],
        )

        self.assertEqual([a.name for a in manifest.select_assets()], ["ring_mesh", "glow_tex"])
        self.assertEqual([a.name for a in manifest.select_assets(only="glow_tex")], ["glow_tex"])

        with self.assertRaises(AssetNotFoundError):
            manifest.select_assets(only="no_existe")

    def test_pending_uploads_detects_new_and_modified_assets(self) -> None:
        up_to_date = MeshEntry(
            name="core",
            generator="sphere",
            params={"r": 1},
            generator_hash="sha256:111",
            asset_id="rbxassetid://100",
            uploaded_hash="sha256:111",
        )
        modified = MeshEntry(
            name="outer_ring",
            generator="torus",
            params={"r": 3},
            generator_hash="sha256:222",
            asset_id="rbxassetid://200",
            uploaded_hash="sha256:old",
        )
        brand_new = TextureEntry(
            name="sparks",
            generator="spark_sheet",
            kind="flipbook",
            params={"frames": 8},
            generator_hash="sha256:333",
            asset_id=None,
        )
        manifest = EffectManifest(
            name="plasma",
            meshes=[up_to_date, modified],
            textures=[brand_new],
        )

        self.assertEqual([a.name for a in manifest.pending_uploads()], ["outer_ring", "sparks"])
        self.assertEqual([a.name for a in manifest.pending_uploads(only="core")], [])
        self.assertEqual([a.name for a in manifest.pending_uploads(only="core", force=True)], ["core"])

        brand_new.mark_uploaded("rbxassetid://300")
        self.assertFalse(brand_new.needs_upload())
        self.assertEqual(brand_new.asset_id, "rbxassetid://300")
        self.assertEqual(brand_new.uploaded_hash, "sha256:333")

    def test_validation_rejects_invalid_names_duplicates_and_corrupt_json(self) -> None:
        with self.assertRaises(InvalidManifestError):
            EffectManifest(name="../escape")

        with self.assertRaises(InvalidManifestError):
            EffectManifest(name="con espacios")

        with self.assertRaises(InvalidManifestError):
            EffectManifest(
                name="dup_effect",
                meshes=[MeshEntry(name="shared_name", generator="g1")],
                textures=[TextureEntry(name="shared_name", generator="g2")],
            )

        with self.assertRaises(InvalidManifestError):
            TextureEntry(name="bad_tex", generator="g1", kind="spritesheet")

        with self.assertRaises(InvalidManifestError):
            MeshEntry(name="bad_path", generator="g1", output="../outside.obj")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(ManifestNotFoundError):
                load_manifest("inexistente", base_dir=base)

            bad_file = base / "effects" / "roto" / "manifest.json"
            bad_file.parent.mkdir(parents=True)
            bad_file.write_text("{json invalido", encoding="utf-8")
            with self.assertRaises(InvalidManifestError):
                EffectManifest.load(bad_file)

            wrong_root = base / "effects" / "lista" / "manifest.json"
            wrong_root.parent.mkdir(parents=True)
            wrong_root.write_text(json.dumps(["no", "es", "objeto"]), encoding="utf-8")
            with self.assertRaises(InvalidManifestError):
                EffectManifest.load(wrong_root)


if __name__ == "__main__":
    unittest.main()
