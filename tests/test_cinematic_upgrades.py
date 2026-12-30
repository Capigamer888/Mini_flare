"""Pruebas unitarias para el upgrade cinematográfico 100/100 (audio, escala studs, Normal/Alpha, Open Cloud)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from vfxcli import cli
from vfxcli.generators import ai_mesh, audio as audio_gen
from vfxcli.manifest import (
    AudioEntry,
    EffectManifest,
    InvalidManifestError,
    MeshEntry,
    TextureEntry,
    create_effect_scaffold,
    load_manifest,
)
from vfxcli.remote import _build_remote_payload
from vfxcli.roblox import luau_builder, uploader

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_SCRIPTS_DIR = REPO_ROOT / "vfxcli" / "generators" / "blender_scripts"
GPU_WORKER_DIR = REPO_ROOT / "gpu_worker"
SKILL_MD_PATH = REPO_ROOT / ".agent" / "skills" / "mini-flare-vfx" / "SKILL.md"


def _make_mock_response(
    status_code: int = 200,
    json_data: object = None,
    text: str = "",
    headers: dict[str, str] | None = None,
) -> mock.Mock:
    resp = mock.Mock()
    resp.status_code = status_code
    resp.headers = headers or {}
    if json_data is not None:
        resp.json.return_value = json_data
        resp.text = json.dumps(json_data)
    else:
        resp.json.side_effect = ValueError("No JSON")
        resp.text = text
    return resp


def _assert_luau_blocks_balanced(test_case: unittest.TestCase, code: str) -> None:
    stripped = re.sub(r"--[^\n]*", "", code)
    stripped = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)
    test_case.assertEqual(stripped.count("("), stripped.count(")"))
    test_case.assertEqual(stripped.count("{"), stripped.count("}"))
    test_case.assertEqual(stripped.count("["), stripped.count("]"))
    openers = len(re.findall(r"\b(?:function|if|for|while)\b", stripped))
    closers = len(re.findall(r"\bend\b", stripped))
    test_case.assertEqual(openers, closers)


class TestCinematicAudioGenerator(unittest.TestCase):
    """Valida los 5 patrones de audio.py (.ogg Vorbis, duración, sin clipping, determinismo)."""

    def test_all_five_patterns_generate_valid_ogg_without_clipping(self) -> None:
        pattern_cases = (
            ("sub_drop", {"pattern": "sub_drop", "duration": 1.2, "start_hz": 72.0, "end_hz": 42.0, "seed": 2049}),
            ("horror_riser", {"pattern": "horror_riser", "duration": 1.4, "base_hz": 100.0, "seed": 2049}),
            ("heartbeat_loop", {"pattern": "heartbeat_loop", "bpm": 72.0, "beats": 2, "seed": 2049}),
            ("wood_creak", {"pattern": "wood_creak", "duration": 1.0, "resonance_hz": 310.0, "seed": 2049}),
            ("thread_snap", {"pattern": "thread_snap", "duration": 0.55, "tension_hz": 680.0, "seed": 2049}),
        )

        with tempfile.TemporaryDirectory() as tmp:
            for name, params in pattern_cases:
                with self.subTest(pattern=name):
                    out_path = Path(tmp) / f"{name}.ogg"
                    # Verificar señal PCM cruda normalizada a -1 dBFS (~0.89125).
                    raw_samples = audio_gen.AUDIO_PATTERNS[name](params, audio_gen.DEFAULT_SAMPLE_RATE)
                    self.assertEqual(raw_samples.ndim, 1)
                    self.assertGreater(raw_samples.size, 0)
                    self.assertTrue(np.all(np.isfinite(raw_samples)))
                    raw_peak = float(np.max(np.abs(raw_samples)))
                    self.assertGreater(raw_peak, 0.80)
                    self.assertLessEqual(raw_peak, audio_gen.TARGET_PEAK_LINEAR + 1e-4)

                    # Generar archivo .ogg y validar lectura real con soundfile.
                    written = audio_gen.generate(params, out_path)
                    self.assertEqual(written, out_path)
                    self.assertTrue(out_path.is_file())
                    header = out_path.read_bytes()[:4]
                    self.assertEqual(header, b"OggS")

                    info = sf.info(str(out_path))
                    self.assertEqual(info.samplerate, 44100)
                    self.assertGreater(info.duration, 0.3)

                    decoded, sr = sf.read(str(out_path), dtype="float32")
                    self.assertEqual(sr, 44100)
                    self.assertTrue(np.all(np.isfinite(decoded)))
                    self.assertLess(float(np.max(np.abs(decoded))), 1.0)

    def test_audio_determinism_by_seed(self) -> None:
        params_a = {"pattern": "wood_creak", "duration": 0.8, "seed": 77}
        params_b = {"pattern": "wood_creak", "duration": 0.8, "seed": 77}
        params_c = {"pattern": "wood_creak", "duration": 0.8, "seed": 999}

        samples_a = audio_gen.AUDIO_PATTERNS["wood_creak"](params_a, 44100)
        samples_b = audio_gen.AUDIO_PATTERNS["wood_creak"](params_b, 44100)
        samples_c = audio_gen.AUDIO_PATTERNS["wood_creak"](params_c, 44100)

        np.testing.assert_array_equal(samples_a, samples_b)
        self.assertFalse(np.array_equal(samples_a, samples_c))

    def test_invalid_audio_pattern_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audio_gen.generate({"pattern": "laser_dolphin"}, Path(tmp) / "bad.ogg")

    def test_wav_fallback_when_soundfile_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target_ogg = Path(tmp) / "snap.ogg"
            with mock.patch.object(audio_gen, "sf", None):
                written = audio_gen.generate(
                    {"pattern": "thread_snap", "duration": 0.4, "seed": 11},
                    target_ogg,
                )
            self.assertEqual(written.suffix, ".wav")
            self.assertTrue(written.is_file())
            self.assertEqual(written.read_bytes()[:4], b"RIFF")


class TestAudioManifestCliAndLuau(unittest.TestCase):
    """Valida AudioEntry en manifest.py, init/bake CLI, upload Open Cloud y ASSETS.audio en Luau."""

    def test_manifest_audio_entry_roundtrip_and_backward_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Manifiesto legado sin clave "audio" sigue cargando sin errores.
            legacy_path = Path(tmp) / "legacy.json"
            legacy_path.write_text(
                json.dumps({"name": "legacy_fx", "version": "0.1.0", "meshes": [], "textures": []}),
                encoding="utf-8",
            )
            legacy_loaded = EffectManifest.load(legacy_path)
            self.assertEqual(legacy_loaded.audio, [])

            # AudioEntry por defecto apunta a audio/<nombre>.ogg.
            entry = AudioEntry(
                name="climax_drop",
                generator="audio",
                params={"pattern": "sub_drop", "duration": 1.2, "seed": 5},
            )
            self.assertEqual(entry.output, "audio/climax_drop.ogg")
            self.assertEqual(entry.asset_type, "audio")

            manifest = EffectManifest(name="cine_fx")
            manifest.add_audio(entry)
            saved = manifest.save(Path(tmp) / "cine.json")
            reloaded = EffectManifest.load(saved)
            self.assertEqual(reloaded, manifest)
            self.assertEqual(reloaded.get_asset("climax_drop"), entry)

            # Extensión inválida rechazada.
            with self.assertRaises(InvalidManifestError):
                AudioEntry(name="bad_ext", generator="audio", output="audio/bad_ext.png")

            # Nombre duplicado entre texture y audio rechazado.
            with self.assertRaises(InvalidManifestError):
                manifest.add_texture(TextureEntry(name="climax_drop", generator="textures"))

    def test_cli_init_creates_audio_dir_and_bake_generates_ogg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            effect_dir, manifest = create_effect_scaffold("horror_test", base_dir=tmp)
            self.assertTrue((effect_dir / "audio").is_dir())

            manifest.add_audio(
                AudioEntry(
                    name="creak_lid",
                    generator="audio",
                    params={"pattern": "wood_creak", "duration": 0.6, "seed": 21},
                )
            )
            manifest.save(effect_dir / "manifest.json")

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli.main(["bake", "horror_test", "--only", "creak_lid", "--dir", tmp])
            self.assertEqual(rc, 0)

            ogg_path = effect_dir / "audio" / "creak_lid.ogg"
            self.assertTrue(ogg_path.is_file())
            self.assertEqual(ogg_path.read_bytes()[:4], b"OggS")

            updated = load_manifest("horror_test", base_dir=tmp)
            self.assertIsNotNone(updated.get_asset("creak_lid").generator_hash)

    def test_uploader_maps_ogg_and_mp3_to_audio_and_handles_quota_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ogg_path = Path(tmp) / "snap.ogg"
            mp3_path = Path(tmp) / "riser.mp3"
            ogg_path.write_bytes(b"OggS-fake-vorbis-data")
            mp3_path.write_bytes(b"ID3-fake-mp3-data")

            ogg_payload = uploader.prepare_upload_payload(ogg_path)
            self.assertEqual(ogg_payload.asset_type, "Audio")
            self.assertEqual(ogg_payload.content_type, "audio/ogg")

            mp3_payload = uploader.prepare_upload_payload(mp3_path)
            self.assertEqual(mp3_payload.asset_type, "Audio")
            self.assertEqual(mp3_payload.content_type, "audio/mpeg")

            cfg = uploader.RobloxConfig(api_key="test-key", creator_id="123456", creator_type="user")
            audio_entry = AudioEntry(name="snap", generator="audio", params={"pattern": "thread_snap"})

            # Subida exitosa mockeada.
            session = mock.Mock()
            session.post.return_value = _make_mock_response(
                200,
                json_data={"path": "operations/audio-op-1", "done": False},
            )
            session.get.return_value = _make_mock_response(
                200,
                json_data={"done": True, "response": {"assetId": "777888999"}},
            )
            asset_id = uploader.upload_asset(
                audio_entry,
                ogg_path,
                config=cfg,
                session=session,
                sleep_fn=lambda _: None,
            )
            self.assertEqual(asset_id, "rbxassetid://777888999")
            sent_request_json = json.loads(session.post.call_args.kwargs["files"]["request"][1])
            self.assertEqual(sent_request_json["assetType"], "Audio")
            self.assertEqual(session.post.call_args.kwargs["files"]["fileContent"][2], "audio/ogg")

            # Error HTTP 403 en Audio -> RobloxAudioQuotaError (mientras 401 sigue siendo RobloxAuthError).
            session_403 = mock.Mock()
            session_403.post.return_value = _make_mock_response(
                403,
                json_data={"message": "Monthly audio upload quota exceeded"},
            )
            with self.assertRaises(uploader.RobloxAudioQuotaError):
                uploader.upload_asset(
                    audio_entry,
                    ogg_path,
                    config=cfg,
                    session=session_403,
                    sleep_fn=lambda _: None,
                )

            session_429 = mock.Mock()
            session_429.post.return_value = _make_mock_response(
                429,
                json_data={"message": "Audio upload limit reached"},
            )
            with self.assertRaises(uploader.RobloxAudioQuotaError):
                uploader.upload_asset(
                    audio_entry,
                    ogg_path,
                    config=cfg,
                    session=session_429,
                    max_retries=1,
                    sleep_fn=lambda _: None,
                )

            session_401 = mock.Mock()
            session_401.post.return_value = _make_mock_response(401, json_data={"message": "Invalid API key"})
            with self.assertRaises(uploader.RobloxAuthError):
                uploader.upload_asset(
                    audio_entry,
                    ogg_path,
                    config=cfg,
                    session=session_401,
                    sleep_fn=lambda _: None,
                )

    def test_cli_upload_preserves_mesh_and_texture_ids_when_audio_hits_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            effect_dir, manifest = create_effect_scaffold("quota_resilience", base_dir=tmp)
            mesh_entry = MeshEntry(name="ring", generator="meshes", output="meshes/ring.glb")
            tex_entry = TextureEntry(name="smoke", generator="textures", kind="flipbook", output="textures/smoke.png")
            audio_entry = AudioEntry(name="drop", generator="audio", params={"pattern": "sub_drop"})
            mesh_entry.mark_baked("sha256:mesh")
            tex_entry.mark_baked("sha256:tex")
            audio_entry.mark_baked("sha256:audio")
            manifest.add_mesh(mesh_entry)
            manifest.add_texture(tex_entry)
            manifest.add_audio(audio_entry)
            manifest.save(effect_dir / "manifest.json")

            (effect_dir / "meshes" / "ring.glb").write_bytes(b"glTF-dummy")
            (effect_dir / "textures" / "smoke.png").write_bytes(b"\x89PNG-dummy")
            (effect_dir / "audio" / "drop.ogg").write_bytes(b"OggS-dummy")

            def fake_upload(asset, _path):
                if asset.asset_type == "mesh":
                    return "rbxassetid://101010"
                if asset.asset_type == "texture":
                    return "rbxassetid://202020"
                raise uploader.RobloxAudioQuotaError("Cuota mensual de audio agotada", status_code=403)

            buf = io.StringIO()
            with mock.patch.object(cli, "resolve_uploader", return_value=fake_upload), mock.patch("sys.stdout", buf):
                rc = cli.main(["upload", "quota_resilience", "--dir", tmp])

            self.assertEqual(rc, 0)
            output_text = buf.getvalue()
            self.assertIn("[WARN]", output_text)
            self.assertIn("drop", output_text)

            reloaded = load_manifest("quota_resilience", base_dir=tmp)
            self.assertEqual(reloaded.get_asset("ring").asset_id, "rbxassetid://101010")
            self.assertEqual(reloaded.get_asset("smoke").asset_id, "rbxassetid://202020")
            self.assertIsNone(reloaded.get_asset("drop").asset_id)

    def test_luau_builder_includes_assets_audio_table_and_balanced_syntax(self) -> None:
        manifest = EffectManifest(
            name="domain_cinematic",
            audio=[
                AudioEntry(
                    name="slow_heart",
                    generator="audio",
                    params={"pattern": "heartbeat_loop", "bpm": 60},
                    asset_id="rbxassetid://555001",
                ),
                AudioEntry(
                    name="climax_drop",
                    generator="audio",
                    params={"pattern": "sub_drop"},
                    asset_id="rbxassetid://555002",
                ),
            ],
        )

        main_code = luau_builder.render_main_lua(manifest)
        self.assertIn("audio = {", main_code)
        self.assertIn('["slow_heart"] = {', main_code)
        self.assertIn('id = "rbxassetid://555001"', main_code)
        self.assertIn("looped = true,", main_code)
        self.assertIn('["climax_drop"] = {', main_code)
        self.assertIn("looped = false,", main_code)
        _assert_luau_blocks_balanced(self, main_code)

        empty_code = luau_builder.render_main_lua(EffectManifest(name="empty_fx"))
        self.assertIn("\taudio = {},", empty_code)
        _assert_luau_blocks_balanced(self, empty_code)


class TestScaleCalibrationNormalAlphaAndPropagation(unittest.TestCase):
    """Valida target_size_studs, Normal Map, Alpha en roblox_optimizer y su propagación completa."""

    def test_blender_and_gpu_worker_scripts_parse_cleanly_and_expose_features(self) -> None:
        optimizer_path = BLENDER_SCRIPTS_DIR / "roblox_optimizer.py"
        opt_source = optimizer_path.read_text(encoding="utf-8")
        tree = ast.parse(opt_source, filename=str(optimizer_path))

        fn_args: dict[str, list[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                fn_args[node.name] = [
                    *(arg.arg for arg in node.args.args),
                    *(arg.arg for arg in node.args.kwonlyargs),
                ]

        self.assertIn("scale_to_target_size", fn_args)
        self.assertIn("bake_multimaterial_pbr", fn_args)
        self.assertIn("object_has_image_textures", fn_args)
        self.assertIn("target_size_studs", fn_args["optimize_and_export"])
        self.assertIn("preserve_existing_textures", fn_args["optimize_and_export"])
        self.assertIn("--target-size-studs", opt_source)
        self.assertIn("--force-material-preset", opt_source)

        # Nuevos scripts hard-surface multi-material (victorian_briefcase y puppet_crossbar).
        for hs_script in ("victorian_briefcase.py", "puppet_crossbar.py"):
            hs_path = BLENDER_SCRIPTS_DIR / hs_script
            hs_src = hs_path.read_text(encoding="utf-8")
            ast.parse(hs_src, filename=str(hs_path))
            self.assertIn("bake_multimaterial_pbr", hs_src, f"Falta bake_multimaterial_pbr en {hs_script}")
        self.assertIn('type="NORMAL"', opt_source)
        self.assertIn("ShaderNodeNormalMap", opt_source)
        self.assertIn("Non-Color", opt_source)
        self.assertIn('"tattered_shadow"', opt_source)
        self.assertIn('"has_alpha": True', opt_source)
        self.assertIn('"alpha_mode": "BLEND"', opt_source)
        self.assertIn("_merge_alpha_into_color_image", opt_source)

        # Propagación en los 3 scripts generadores de Blender (leídos desde --config-json).
        for script_name in ("organic_tendrils.py", "sculpted_spike_cluster.py", "cloth_ribbon.py"):
            path = BLENDER_SCRIPTS_DIR / script_name
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))
            self.assertIn('params.get("target_size_studs")', src, f"Falta lectura de target_size_studs en {script_name}")
            self.assertIn("target_size_studs=target_size_studs", src, f"Falta propagación en {script_name}")

        # Propagación en gpu_worker/server.py y gpu_worker/ai_mesh_runner.py.
        server_src = (GPU_WORKER_DIR / "server.py").read_text(encoding="utf-8")
        ast.parse(server_src, filename="gpu_worker/server.py")
        self.assertIn("target_size_studs", server_src)
        self.assertIn("--target-size-studs", server_src)

        runner_src = (GPU_WORKER_DIR / "ai_mesh_runner.py").read_text(encoding="utf-8")
        ast.parse(runner_src, filename="gpu_worker/ai_mesh_runner.py")
        self.assertIn("--target-size-studs", runner_src)
        self.assertIn("target_size_studs", runner_src)

    def test_ai_mesh_and_remote_payload_validate_and_propagate_target_size_studs(self) -> None:
        validated = ai_mesh._validate_params({"prompt": "cursed porcelain puppet mask", "target_size_studs": 14.5})
        self.assertEqual(validated["target_size_studs"], 14.5)

        with self.assertRaises(ValueError):
            ai_mesh._validate_params({"prompt": "cursed mask", "target_size_studs": 0})
        with self.assertRaises(ValueError):
            ai_mesh._validate_params({"prompt": "cursed mask", "target_size_studs": -3.0})

        payload = _build_remote_payload(
            "ai_mesh",
            {"prompt": "cursed porcelain puppet mask", "target_size_studs": 18.0, "seed": 2049},
        )
        self.assertEqual(payload["target_size_studs"], 18.0)
        self.assertEqual(payload["params"]["target_size_studs"], 18.0)

    def test_skill_md_documents_cinematic_100_standard(self) -> None:
        skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
        for marker in (
            "target_size_studs",
            "sub_drop",
            "horror_riser",
            "heartbeat_loop",
            "wood_creak",
            "thread_snap",
            "Estándar Cinematográfico 100/100",
            "Enum.Technology.Future",
            "Spring",
            "Hitstop",
            "EqualizerSoundEffect",
            "ReverbSoundEffect",
            "ReplicatedStorage/VFX/<efecto>/Assets",
            "SurfaceAppearance",
        ):
            self.assertIn(marker, skill_text, f"Falta '{marker}' en SKILL.md")


if __name__ == "__main__":
    unittest.main()
