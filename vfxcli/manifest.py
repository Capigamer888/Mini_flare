"""Lectura, escritura y validación de ``manifest.json`` por efecto para vfxcli."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Optional, Union

DEFAULT_EFFECTS_DIR = "effects"
MANIFEST_FILENAME = "manifest.json"
DEFAULT_VERSION = "0.1.0"
EFFECT_SUBDIRS = ("meshes", "textures", "audio", "luau")
VALID_MESH_EXTENSIONS = (".obj", ".glb", ".fbx")
VALID_AUDIO_EXTENSIONS = (".ogg", ".mp3", ".wav")
GLB_DEFAULT_GENERATORS = ("blender_meshes", "ai_mesh")
VALID_TEXTURE_KINDS = ("texture", "flipbook")

_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class ManifestError(Exception):
    """Error base para operaciones relacionadas con manifiestos."""


class EffectAlreadyExistsError(ManifestError):
    """Se lanza cuando el efecto ya existe y no se indicó ``force=True``."""


class ManifestNotFoundError(ManifestError):
    """Se lanza cuando no existe ``manifest.json`` para el efecto solicitado."""


class AssetNotFoundError(ManifestError):
    """Se lanza cuando un asset solicitado (por ejemplo vía ``--only``) no existe."""


class InvalidManifestError(ManifestError):
    """Se lanza cuando los datos del manifiesto o los nombres son inválidos."""


def validate_slug(value: str, label: str = "nombre") -> str:
    """Valida que un nombre de efecto o asset sea seguro para rutas y Luau."""
    if not isinstance(value, str) or not value or not _SLUG_PATTERN.match(value):
        raise InvalidManifestError(
            f"El {label} '{value}' es inválido. Usa solo letras, números, '-' o '_', "
            "comenzando por letra o número."
        )
    return value


def compute_generator_hash(
    generator: str,
    params: dict[str, Any],
    generator_source: Optional[str] = None,
) -> str:
    """Calcula un hash SHA-256 determinista del generador y sus parámetros."""
    if not isinstance(generator, str) or not generator.strip():
        raise InvalidManifestError("El nombre del generador debe ser un texto no vacío.")
    if not isinstance(params, dict):
        raise InvalidManifestError("Los parámetros del generador deben ser un diccionario.")

    payload: dict[str, Any] = {
        "generator": generator,
        "params": params,
    }
    if generator_source is not None:
        payload["source"] = generator_source

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _validate_optional_str(value: Any, field_name: str) -> Optional[str]:
    if value is not None and not isinstance(value, str):
        raise InvalidManifestError(f"El campo '{field_name}' debe ser una cadena o null.")
    return value


@dataclass
class AssetEntry:
    """Modelo base para un asset declarado en ``manifest.json``."""

    name: str
    generator: str
    params: dict[str, Any] = field(default_factory=dict)
    output: Optional[str] = None
    generator_hash: Optional[str] = None
    asset_id: Optional[str] = None
    uploaded_hash: Optional[str] = None

    @property
    def asset_type(self) -> str:
        raise NotImplementedError

    def _validate_common(self, default_subdir: str, default_ext: str) -> None:
        validate_slug(self.name, label="nombre de asset")
        if not isinstance(self.generator, str) or not self.generator.strip():
            raise InvalidManifestError(
                f"El asset '{self.name}' debe definir un campo 'generator' no vacío."
            )
        if not isinstance(self.params, dict):
            raise InvalidManifestError(
                f"El asset '{self.name}' debe definir 'params' como objeto JSON."
            )
        _validate_optional_str(self.output, "output")
        _validate_optional_str(self.generator_hash, "generator_hash")
        _validate_optional_str(self.asset_id, "asset_id")
        _validate_optional_str(self.uploaded_hash, "uploaded_hash")

        if self.output is None:
            self.output = f"{default_subdir}/{self.name}.{default_ext}"
        else:
            output_path = Path(self.output)
            if output_path.is_absolute() or ".." in output_path.parts:
                raise InvalidManifestError(
                    f"La ruta 'output' del asset '{self.name}' debe ser relativa dentro del efecto: '{self.output}'."
                )

    def compute_hash(self, generator_source: Optional[str] = None) -> str:
        """Devuelve el hash determinista actual del generador + parámetros."""
        return compute_generator_hash(
            self.generator,
            self.params,
            generator_source=generator_source,
        )

    def needs_bake(self, generator_source: Optional[str] = None) -> bool:
        """Indica si el asset debe regenerarse por cambios en generador/parámetros."""
        return self.generator_hash != self.compute_hash(generator_source=generator_source)

    def needs_upload(self) -> bool:
        """Indica si el asset es nuevo (sin ``asset_id``) o fue modificado tras subirlo."""
        if self.asset_id is None:
            return True
        if self.generator_hash is not None and self.uploaded_hash != self.generator_hash:
            return True
        return False

    def mark_baked(self, generator_hash: str) -> None:
        """Registra el hash del generador tras ejecutar ``bake``."""
        self.generator_hash = generator_hash

    def mark_uploaded(self, asset_id: str) -> None:
        """Registra el ``asset_id`` de Roblox y el hash correspondiente a la subida."""
        if not isinstance(asset_id, str) or not asset_id.strip():
            raise InvalidManifestError("El 'asset_id' de Roblox debe ser una cadena no vacía.")
        self.asset_id = asset_id
        self.uploaded_hash = self.generator_hash


@dataclass
class MeshEntry(AssetEntry):
    """Representa una malla 3D definida en el manifiesto del efecto."""

    def __post_init__(self) -> None:
        default_ext = "glb" if self.generator in GLB_DEFAULT_GENERATORS else "obj"
        self._validate_common(default_subdir="meshes", default_ext=default_ext)
        assert self.output is not None
        ext = Path(self.output).suffix.lower()
        if ext not in VALID_MESH_EXTENSIONS:
            valid = ", ".join(VALID_MESH_EXTENSIONS)
            raise InvalidManifestError(
                f"La extensión '{ext}' de la malla '{self.name}' no es válida. "
                f"Usa una de: {valid}."
            )

    @property
    def asset_type(self) -> str:
        return "mesh"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "generator": self.generator,
            "params": self.params,
            "output": self.output,
            "generator_hash": self.generator_hash,
            "asset_id": self.asset_id,
            "uploaded_hash": self.uploaded_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeshEntry:
        if not isinstance(data, dict):
            raise InvalidManifestError("Cada entrada en 'meshes' debe ser un objeto JSON.")
        if "name" not in data or "generator" not in data:
            raise InvalidManifestError("Cada malla debe incluir los campos 'name' y 'generator'.")
        return cls(
            name=data["name"],
            generator=data["generator"],
            params=dict(data.get("params", {})),
            output=data.get("output"),
            generator_hash=data.get("generator_hash"),
            asset_id=data.get("asset_id"),
            uploaded_hash=data.get("uploaded_hash"),
        )


@dataclass
class TextureEntry(AssetEntry):
    """Representa una textura 2D o flipbook definida en el manifiesto del efecto."""

    kind: str = "texture"

    def __post_init__(self) -> None:
        self._validate_common(default_subdir="textures", default_ext="png")
        if self.kind not in VALID_TEXTURE_KINDS:
            valid = ", ".join(VALID_TEXTURE_KINDS)
            raise InvalidManifestError(
                f"El campo 'kind' de la textura '{self.name}' debe ser uno de: {valid}."
            )

    @property
    def asset_type(self) -> str:
        return "texture"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "generator": self.generator,
            "params": self.params,
            "output": self.output,
            "generator_hash": self.generator_hash,
            "asset_id": self.asset_id,
            "uploaded_hash": self.uploaded_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextureEntry:
        if not isinstance(data, dict):
            raise InvalidManifestError("Cada entrada en 'textures' debe ser un objeto JSON.")
        if "name" not in data or "generator" not in data:
            raise InvalidManifestError("Cada textura debe incluir los campos 'name' y 'generator'.")
        return cls(
            name=data["name"],
            generator=data["generator"],
            kind=data.get("kind", "texture"),
            params=dict(data.get("params", {})),
            output=data.get("output"),
            generator_hash=data.get("generator_hash"),
            asset_id=data.get("asset_id"),
            uploaded_hash=data.get("uploaded_hash"),
        )


@dataclass
class AudioEntry(AssetEntry):
    """Representa un archivo de audio SFX (.ogg, .mp3 o .wav) en el manifiesto."""

    def __post_init__(self) -> None:
        self._validate_common(default_subdir="audio", default_ext="ogg")
        assert self.output is not None
        ext = Path(self.output).suffix.lower()
        if ext not in VALID_AUDIO_EXTENSIONS:
            valid = ", ".join(VALID_AUDIO_EXTENSIONS)
            raise InvalidManifestError(
                f"La extensión '{ext}' del audio '{self.name}' no es válida. "
                f"Usa una de: {valid}."
            )

    @property
    def asset_type(self) -> str:
        return "audio"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "generator": self.generator,
            "params": self.params,
            "output": self.output,
            "generator_hash": self.generator_hash,
            "asset_id": self.asset_id,
            "uploaded_hash": self.uploaded_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioEntry:
        if not isinstance(data, dict):
            raise InvalidManifestError("Cada entrada en 'audio' debe ser un objeto JSON.")
        if "name" not in data or "generator" not in data:
            raise InvalidManifestError("Cada audio debe incluir los campos 'name' y 'generator'.")
        return cls(
            name=data["name"],
            generator=data["generator"],
            params=dict(data.get("params", {})),
            output=data.get("output"),
            generator_hash=data.get("generator_hash"),
            asset_id=data.get("asset_id"),
            uploaded_hash=data.get("uploaded_hash"),
        )


ManifestAsset = Union[MeshEntry, TextureEntry, AudioEntry]


@dataclass
class EffectManifest:
    """Manifiesto completo (``manifest.json``) de un efecto VFX."""

    name: str
    version: str = DEFAULT_VERSION
    meshes: list[MeshEntry] = field(default_factory=list)
    textures: list[TextureEntry] = field(default_factory=list)
    audio: list[AudioEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        validate_slug(self.name, label="nombre de efecto")
        if not isinstance(self.version, str) or not self.version.strip():
            raise InvalidManifestError("El campo 'version' debe ser una cadena no vacía.")
        if not isinstance(self.meshes, list) or not all(isinstance(m, MeshEntry) for m in self.meshes):
            raise InvalidManifestError("El campo 'meshes' debe ser una lista de MeshEntry.")
        if not isinstance(self.textures, list) or not all(isinstance(t, TextureEntry) for t in self.textures):
            raise InvalidManifestError("El campo 'textures' debe ser una lista de TextureEntry.")
        if not isinstance(self.audio, list) or not all(isinstance(a, AudioEntry) for a in self.audio):
            raise InvalidManifestError("El campo 'audio' debe ser una lista de AudioEntry.")
        self._validate_unique_asset_names()

    def _validate_unique_asset_names(self) -> None:
        seen: set[str] = set()
        for asset in self.all_assets():
            if asset.name in seen:
                raise InvalidManifestError(
                    f"Nombre de asset duplicado en el manifiesto '{self.name}': '{asset.name}'."
                )
            seen.add(asset.name)

    def all_assets(self) -> list[ManifestAsset]:
        """Devuelve todas las mallas, texturas/flipbooks y audios del manifiesto."""
        return [*self.meshes, *self.textures, *self.audio]

    def get_asset(self, asset_name: str) -> ManifestAsset:
        """Busca un asset por su nombre único dentro del efecto."""
        for asset in self.all_assets():
            if asset.name == asset_name:
                return asset
        raise AssetNotFoundError(
            f"No se encontró el asset '{asset_name}' en el manifiesto de '{self.name}'."
        )

    def select_assets(self, only: Optional[str] = None) -> list[ManifestAsset]:
        """Devuelve todos los assets o únicamente el indicado por ``only``."""
        if only is not None:
            return [self.get_asset(only)]
        return self.all_assets()

    def pending_uploads(
        self,
        only: Optional[str] = None,
        force: bool = False,
    ) -> list[ManifestAsset]:
        """Devuelve los assets nuevos o modificados pendientes de subir a Roblox."""
        candidates = self.select_assets(only=only)
        if force:
            return candidates
        return [asset for asset in candidates if asset.needs_upload()]

    def add_mesh(self, entry: MeshEntry) -> None:
        """Añade una malla verificando que su nombre sea único."""
        if any(asset.name == entry.name for asset in self.all_assets()):
            raise InvalidManifestError(
                f"Ya existe un asset llamado '{entry.name}' en el efecto '{self.name}'."
            )
        self.meshes.append(entry)

    def add_texture(self, entry: TextureEntry) -> None:
        """Añade una textura o flipbook verificando que su nombre sea único."""
        if any(asset.name == entry.name for asset in self.all_assets()):
            raise InvalidManifestError(
                f"Ya existe un asset llamado '{entry.name}' en el efecto '{self.name}'."
            )
        self.textures.append(entry)

    def add_audio(self, entry: AudioEntry) -> None:
        """Añade un asset de audio verificando que su nombre sea único."""
        if any(asset.name == entry.name for asset in self.all_assets()):
            raise InvalidManifestError(
                f"Ya existe un asset llamado '{entry.name}' en el efecto '{self.name}'."
            )
        self.audio.append(entry)

    def to_dict(self) -> dict[str, Any]:
        """Serializa el manifiesto a un diccionario listo para JSON."""
        return {
            "name": self.name,
            "version": self.version,
            "meshes": [mesh.to_dict() for mesh in self.meshes],
            "textures": [texture.to_dict() for texture in self.textures],
            "audio": [audio.to_dict() for audio in self.audio],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EffectManifest:
        """Construye y valida un ``EffectManifest`` a partir de un diccionario."""
        if not isinstance(data, dict):
            raise InvalidManifestError("El contenido de manifest.json debe ser un objeto JSON.")
        if "name" not in data:
            raise InvalidManifestError("El manifiesto debe incluir el campo obligatorio 'name'.")

        raw_meshes = data.get("meshes", [])
        raw_textures = data.get("textures", [])
        raw_audio = data.get("audio", [])
        if not isinstance(raw_meshes, list):
            raise InvalidManifestError("El campo 'meshes' debe ser una lista JSON.")
        if not isinstance(raw_textures, list):
            raise InvalidManifestError("El campo 'textures' debe ser una lista JSON.")
        if not isinstance(raw_audio, list):
            raise InvalidManifestError("El campo 'audio' debe ser una lista JSON.")

        return cls(
            name=data["name"],
            version=data.get("version", DEFAULT_VERSION),
            meshes=[MeshEntry.from_dict(item) for item in raw_meshes],
            textures=[TextureEntry.from_dict(item) for item in raw_textures],
            audio=[AudioEntry.from_dict(item) for item in raw_audio],
        )

    def save(self, path: Union[Path, str]) -> Path:
        """Guarda el manifiesto en disco con formato JSON legible (UTF-8)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        target.write_text(serialized, encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[Path, str]) -> EffectManifest:
        """Carga y valida un ``manifest.json`` desde disco."""
        target = Path(path)
        if not target.is_file():
            raise ManifestNotFoundError(f"No se encontró el manifiesto en '{target}'.")
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise InvalidManifestError(
                f"El archivo '{target}' no contiene JSON válido: {exc}"
            ) from exc
        return cls.from_dict(raw)


def get_effect_dir(effect_name: str, base_dir: Union[Path, str] = ".") -> Path:
    """Devuelve ``<base_dir>/effects/<effect_name>`` validando el nombre."""
    validate_slug(effect_name, label="nombre de efecto")
    return Path(base_dir) / DEFAULT_EFFECTS_DIR / effect_name


def get_manifest_path(effect_name: str, base_dir: Union[Path, str] = ".") -> Path:
    """Devuelve la ruta al archivo ``manifest.json`` del efecto."""
    return get_effect_dir(effect_name, base_dir=base_dir) / MANIFEST_FILENAME


def _build_example_entries() -> tuple[list[MeshEntry], list[TextureEntry]]:
    """Crea entradas de ejemplo para ilustrar el esquema cuando se pide ``--with-examples``."""
    sample_mesh = MeshEntry(
        name="core_mesh",
        generator="sphere_mesh",
        params={"radius": 1.0, "subdivisions": 2},
    )
    sample_texture = TextureEntry(
        name="spark_flipbook",
        generator="noise_flipbook",
        kind="flipbook",
        params={"size": 512, "frames": 16, "grid": [4, 4]},
    )
    return [sample_mesh], [sample_texture]


def create_effect_scaffold(
    effect_name: str,
    base_dir: Union[Path, str] = ".",
    version: str = DEFAULT_VERSION,
    force: bool = False,
    with_examples: bool = False,
) -> tuple[Path, EffectManifest]:
    """Crea ``effects/<effect_name>/``, sus subcarpetas y su ``manifest.json`` inicial."""
    effect_dir = get_effect_dir(effect_name, base_dir=base_dir)
    manifest_path = effect_dir / MANIFEST_FILENAME

    if manifest_path.exists() and not force:
        raise EffectAlreadyExistsError(
            f"El efecto '{effect_name}' ya existe en '{effect_dir}'. "
            "Usa --force para sobrescribir su manifest.json."
        )

    effect_dir.mkdir(parents=True, exist_ok=True)
    for subdir in EFFECT_SUBDIRS:
        (effect_dir / subdir).mkdir(exist_ok=True)

    meshes: list[MeshEntry] = []
    textures: list[TextureEntry] = []
    if with_examples:
        meshes, textures = _build_example_entries()

    manifest = EffectManifest(
        name=effect_name,
        version=version,
        meshes=meshes,
        textures=textures,
    )
    manifest.save(manifest_path)
    return effect_dir, manifest


def load_manifest(effect_name: str, base_dir: Union[Path, str] = ".") -> EffectManifest:
    """Carga el ``manifest.json`` de ``effects/<effect_name>/``."""
    return EffectManifest.load(get_manifest_path(effect_name, base_dir=base_dir))


def save_manifest(manifest: EffectManifest, base_dir: Union[Path, str] = ".") -> Path:
    """Guarda el manifiesto en ``effects/<manifest.name>/manifest.json``."""
    return manifest.save(get_manifest_path(manifest.name, base_dir=base_dir))
