---
name: mini-flare-vfx
description: >-
  Flujo profesional para diseñar, hornear, subir e iterar efectos visuales (VFX)
  en Roblox Studio usando la herramienta local `vfxcli` (CPU, Blender headless o
  GPU remota en Colab/Cloud Run) junto con el MCP de Roblox Studio. Activar cuando
  el usuario pida crear habilidades, ataques, hechizos, impactos, cutscenes o
  ajustar/iterar VFX en Roblox Studio.
---

# Mini-Flare VFX (`vfxcli` + Roblox Studio MCP)

Usa esta skill para construir e iterar efectos visuales de Roblox con arquitectura
procedural reproducible (`manifest.json` -> mallas `.obj`/`.glb` con UVs + flipbooks/estelas
PNG `RGBA` -> subida vía Open Cloud -> scripts Luau con Story Method -> prueba en
Roblox Studio con la tecla `F`).

---

## 1. Referencia exacta de comandos (`python -m vfxcli`)

Invoca **siempre** la CLI con `python -m vfxcli` desde la raíz del proyecto (evita
problemas de `PATH` en Windows). Todos los subcomandos aceptan `--dir <ruta>` (por
defecto `.`).

- **Diagnosticar el entorno local y remoto**:
  ```powershell
  python -m vfxcli doctor [--check-remote]
  ```
  Revisa dependencias Python (`numpy`, `trimesh`, `Pillow`, `requests`, `soundfile`), Blender local
  (`BLENDER_PATH`/`PATH`), credenciales Roblox (`ROBLOX_API_KEY`, `ROBLOX_CREATOR_ID`),
  proveedores AI Mesh y estado del GPU Worker (`VFXCLI_GPU_URL`). Con `--check-remote`
  ejecuta `GET /health` en vivo y reporta `blender`, `gpu`, `cycles_gpu`, `vram` libre/total
  y el backend activo de `ai_mesh`.

- **Inicializar un efecto nuevo**:
  ```powershell
  python -m vfxcli init <nombre_efecto>
  ```
  Flags opcionales: `--effect-version <semver>` (defecto `0.1.0`), `--with-examples`, `--force`.
  Crea `effects/<nombre_efecto>/` con subcarpetas `meshes/`, `textures/`, `audio/`, `luau/` y `manifest.json`.
  Reglas de nombres: solo `[A-Za-z0-9_-]`, empezando por letra o número, y nombres de asset únicos entre `meshes`, `textures` y `audio`.

- **Hornear mallas y texturas (local o en GPU remota)**:
  ```powershell
  python -m vfxcli bake <nombre_efecto> [--only <nombre_asset>] [--force] [--remote]
  ```
  - Sin `--only`: ejecuta los generadores cuyos parámetros o código hayan cambiado (`generator_hash`).
  - Con `--only <nombre_asset>`: regenera **únicamente** ese asset sin tocar otros archivos ni entradas del manifiesto.
  - Con `--force`: regenera aunque el hash no haya cambiado.
  - Con `--remote`: delega los generadores de GPU (`blender_meshes`, `blender_textures`, `ai_mesh`) al servidor configurado en `VFXCLI_GPU_URL` (Google Colab o Cloud Run) usando `VFXCLI_GPU_TOKEN` si existe. Además, si falta Blender local al hornear `blender_meshes` o `blender_textures` pero `VFXCLI_GPU_URL` está configurado, `vfxcli` hace **fallback automático** al GPU Worker y guarda `generator_hash` igual que en local.

- **Subir assets nuevos o modificados a Roblox Open Cloud**:
  ```powershell
  python -m vfxcli upload <nombre_efecto> [--only <nombre_asset>] [--dry-run] [--force]
  ```
  - Sube solo assets sin `asset_id` o con `generator_hash != uploaded_hash`, y persiste `asset_id` + `uploaded_hash` en `manifest.json`.
  - `.png` se sube como `Decal` (`image/png`).
  - `.obj` se convierte automáticamente en memoria a `.glb` con `trimesh` y se sube como `Model` (`model/gltf-binary`). `.glb` (de `blender_meshes` o `ai_mesh`) y `.fbx` se suben directo como `Model`.
  - `.ogg` se sube como `Audio` (`audio/ogg`) y `.mp3` como `Audio` (`audio/mpeg`). Si se agota la cuota mensual de subida de Audio de Roblox (HTTP 403/429), `vfxcli` emite un `[WARN]` claro y conserva intactos todos los `asset_id` de mallas y texturas ya subidas en `manifest.json`.
  - Con `--dry-run`: lista los assets pendientes sin hacer llamadas HTTP.

- **Compilar scripts Luau**:
  ```powershell
  python -m vfxcli build-luau <nombre_efecto>
  ```
  Genera `effects/<nombre_efecto>/luau/Main.lua` y `effects/<nombre_efecto>/luau/Preview.client.lua` a partir de `manifest.json`.

---

## 2. Guía de decisión de generadores y catálogo real

### ¿Qué generador de malla 3D elegir?

| Generador (`manifest.json`) | Formato | Dónde corre | Cuándo elegirlo |
| :--- | :---: | :--- | :--- |
| `"meshes"` | `.obj` | 100% CPU local (instantáneo) | Geometría paramétrica clásica de VFX: arcos de corte, rayos espirales, anillos de choque, coronas de picos y domos (< 5,000 tris). |
| `"blender_meshes"` | `.glb` | Blender 4.x headless o `--remote` GPU Worker | Formas orgánicas complejas procedurales: tentáculos/zarcillos con UVs tubulares, cúmulos esculpidos con Remesh+Displace y telas/cintas rasgadas simuladas con Cloth (< 8,000 tris por defecto). |
| `"ai_mesh"` | `.glb` | GPU Worker remoto (`POST /bake/ai_mesh`) o API (`tripo`/`meshy`) | Esculturas orgánicas figurativas o detalladas imposibles de parametrizar a mano: rostros, dragones, cráneos, garras anatómicas o armas ornamentadas (optimizado con `roblox_optimizer.py` a < 8,000 tris). |

### A. Mallas paramétricas CPU (`"generator": "meshes"`)
Genera `.obj` triangulados en `effects/<nombre_efecto>/meshes/<nombre>.obj` con UVs limpios y límite `< 5,000` triángulos. Despacha mediante `params["shape"]`:

| `shape` | Uso típico en VFX | Parámetros y valores por defecto |
| :--- | :--- | :--- |
| `slash_arc` | Arco de corte afilado en media luna 3D (`U` a lo largo del tajo, `V` del borde interno al filo) | `radius=3.0`, `thickness=1.2`, `angle_deg=180.0`, `curvature=0.25`, `segments=32` |
| `twisted_beam` | Cinta o rayo helicoidal retorcido en `+Y` (`U` ancho, `V` longitud para scroll) | `length=10.0`, `twists=2.0`, `radius=0.6`, `taper=0.5`, `segments=48` |
| `shockwave_ring` | Anillo de onda expansiva biselado en XZ (`U` circunferencia sin costura, `V` perfil radial) | `inner_radius=1.5`, `outer_radius=3.5`, `height=0.6`, `segments=36` |
| `impact_spikes` | Corona de picos irregulares para explosiones, tierra o hielo (`V` de base a punta) | `count=12`, `radius=2.0`, `min_height=1.0`, `max_height=3.0`, `seed=42` |
| `cracked_dome` | Domo semiesférico optimizado con desplazamiento agrietado para escudos o impactos | `radius=3.0`, `subdivisions=3`, `noise_strength=0.08`, `seed=42` |

### B. Mallas orgánicas en Blender 4.x + Bakeo PBR Cycles (`"generator": "blender_meshes"`)
Genera `.glb` optimizados (eje `+Y` arriba, `DECIMATE` automático `< 10,000` tris) en `effects/<nombre_efecto>/meshes/<nombre>.glb`. Despacha mediante `params["shape"]`:

| `shape` | Uso típico en VFX | Parámetros y valores por defecto |
| :--- | :--- | :--- |
| `organic_tendrils` | Zarcillos, tentáculos, raíces o energía serpentina con curvas Bézier 3D, taper y UVs continuos en longitud | `count=5`, `length=6.0`, `thickness=0.26`, `twist=2.0`, `curl=0.85`, `seed=42`, `max_triangles=8000` |
| `sculpted_spike_cluster` | Cúmulo esculpido de garras, cristales o rocas fracturadas (`REMESH` Voxel + `DISPLACE` Voronoi/Clouds) | `count=9`, `radius=2.5`, `height=4.0`, `roughness=0.35`, `seed=42`, `max_triangles=8000` |
| `cloth_ribbon` | Telas, capas o cintas orgánicas onduladas/rasgadas (`CLOTH` congelado en `frame` + `SOLIDIFY`) | `length=8.0`, `width=2.2`, `waves=3`, `frame=15`, `tear_amount=0.25`, `seed=42`, `max_triangles=8000` |
| `victorian_briefcase` | Maletín ocultista victoriano hard-surface con biseles y PBR multi-material separado (cuero mate, hierro cepillado, latón envejecido `#8F7438`) | `part="base"\|"lid"`, `target_size_studs=3.4`, `texture_size=1024`, `max_triangles=6000` (en `"lid"`, el pivote queda en la bisagra trasera) |
| `puppet_crossbar` | Cruceta monumental de marionetista en madera carbonizada mate + abrazaderas, remaches y 8 anillos de hierro oscuro | `target_size_studs=34.0`, `pivot="center"`, `texture_size=1024`, `max_triangles=4800` |

**Acabado PBR horneado en Cycles + calibración de escala (`cycles_bake` + `target_size_studs`, opcional en los 3 shapes)**:
- `target_size_studs`: número float > 0 opcional; escala uniformemente la malla para que su dimensión máxima del bounding box coincida exactamente con esa medida en studs antes de aplicar transformaciones (`Transform Apply`) y exportar el `.glb`.
- Añade `material_preset` en `params` para construir un shader procedural con `Ambient Occlusion`, `Geometry (Pointiness)`, `Noise` y `Voronoi`, hornear mapas `1024x1024` de **Color**, **Roughness**, **Normal Map** (Tangent Space, `Non-Color`, conectado vía `ShaderNodeNormalMap` para relieve real ante `SpotLight`s) y, en presets translúcidos, canal **Alpha** (desgarros orgánicos con `BLEND`/`CLIP`), empaquetados dentro del `.glb` (`Principled BSDF`) para que lleguen listos como `MeshPart` + `SurfaceAppearance` a Roblox Studio:
  - `material_preset`: `"none"` (defecto, sin bakeo), `"obsidian_veins"` (obsidiana oscura con vetas en hendiduras), `"tattered_shadow"` (tela fúnebre mate con bordes ceniza y **desgarros Alpha** `BLEND`), `"bone_porcelain"` (porcelana/hueso antiguo con microgrietas) o `"cursed_gold"` (oro victoriano oxidado con pátina oscura en grietas).
  - Parámetros opcionales: `primary_color` (`#RRGGBB`), `accent_color` (`#RRGGBB`), `texture_size` (defecto `1024`).

### C. Esculturas orgánicas AI 3D (`"generator": "ai_mesh"`)
Genera `.glb` en `effects/<nombre_efecto>/meshes/<nombre>.glb` optimizados para Roblox mediante el GPU Worker (`gpu_worker/colab_worker.ipynb` con `ENABLE_AI_MESH = True` -> `gpu_worker/ai_mesh_runner.py`, o Cloud Run) o proveedores externos:
- **Actívalo solo cuando `python -m vfxcli doctor --check-remote` confirme `ai_mesh` activo** (ej. `ai_mesh=custom_command | ai_backend=hunyuan3d-2` o `hunyuan3d-2mini`/`triposr`/`shap_e`, o `tripo`/`meshy`).
- En Colab, `ai_mesh_runner.py` detecta la VRAM automáticamente (`>= 18 GB` L4/A100 usa `Hunyuan3D-2` fp16 + pintura PBR; `12–17 GB` T4 usa modo ligero `Hunyuan3D-2mini`/`TripoSR` fp16 con offloading) y libera la VRAM al terminar para no afectar a Blender Cycles.
- Parámetros en `params`:
  - `prompt` (**requerido**): descripción detallada de la escultura (ej. `"stylized roaring obsidian dragon head for anime game VFX, clean silhouette"`).
  - `max_triangles`: límite tras optimización (defecto `8000`, máximo `9999`).
  - `target_size_studs`: tamaño máximo exacto en studs tras optimización (opcional, altamente recomendado para calibrar esculturas de Hunyuan3D al tamaño exacto de escena).
  - `pivot`: `"bottom"` (defecto) o `"center"`.
  - `seed`: entero determinista (defecto `42`).
  - `provider`: `"remote"` (defecto, usa `VFXCLI_GPU_URL`), `"tripo"` (`TRIPO_API_KEY`) o `"meshy"` (`MESHY_API_KEY`).

### D. Texturas y Flipbooks CPU rápidos (`"generator": "textures"`)
Genera PNG `RGBA` en `effects/<nombre_efecto>/textures/<nombre>.png`, reproducibles con `seed` y con margen hacia alfa `0` en los bordes de cada celda para evitar sangrado. Despacha mediante `params["pattern"]`:

- **Parámetros comunes**:
  - `size`: resolución cuadrada (defecto `1024`, divisible entre `grid`).
  - `grid`: `4` (`Grid4x4` = 16 cuadros), `8` (`Grid8x8` = 64 cuadros) o `1` (textura estática/tileable). También acepta lista cuadrada como `[4, 4]`.
  - `color_mode`:
    - `"tintable"` (defecto): luminancia blanca/gris con alfa limpio; úsalo cuando quieras controlar la paleta dinámicamente en Roblox con `ParticleEmitter.Color` (`ColorSequence`).
    - `"colored"`: aplica `primary_color` (defecto `"#FFE066"`) y `secondary_color` (defecto `"#CC2900"`, en `#RRGGBB`, `#RGB` o `[r, g, b]`) con transición de color a lo largo de los cuadros.
  - `seed`: entero determinista (defecto `42`).

| `pattern` | Evolución cuadro a cuadro | `grid` por defecto | Parámetros específicos (por defecto) |
| :--- | :--- | :---: | :--- |
| `evolving_slash` | Arco que nace afilado y brillante, se fractura con ruido orgánico y se disipa en brasas/chispas | `4` | `arc_span_deg=150.0`, `thickness=0.28`, `erosion_strength=1.0`, `spark_density=1.0` |
| `energy_burst` | Explosión radial fBm que inicia sólida, se expande formando un anillo hueco central y se desintegra | `4` | `ray_count=10`, `turbulence=0.45`, `ring_thickness=0.28` |
| `crack_spread` | Grietas ramificadas que nacen del centro, se extienden, brillan en el clímax y se apagan orgánicamente | `4` | `branch_count=7`, `crack_width=0.032`, `glow_intensity=0.85` |
| `wispy_trail` | Filamentos vaporosos retorcidos sin aspecto rectangular; sin costura horizontal en X si `grid=1` | `1` | `waves=3`, `turbulence=0.50`, `thickness=0.42` |

**Guía rápida de `grid`**:
- `grid=4` (`Grid4x4`): recomendado por defecto para `ParticleEmitter` (`256x256` por cuadro en `1024x1024`).
- `grid=8` (`Grid8x8`): animaciones largas o en cámara lenta (`128x128` por cuadro en `1024x1024`).
- `grid=1`: exclusivamente para `Beam` y `Trail` con scroll continuo en X (`wispy_trail`).

### E. Flipbooks volumétricos y PBR en Blender Cycles GPU (`"generator": "blender_textures"`)
Renderiza flipbooks `4x4` u `8x8` (`1024x1024` PNG `RGBA`, fondo transparente `film_transparent = True`, sin sangrado entre celdas) usando **Cycles GPU CUDA** (con fallback automático a CPU + denoising). Soporta `bake --remote` (`POST /bake/blender_textures`) y fallback automático al GPU Worker si falta Blender local:

| `pattern` | Qué genera en Cycles 3D | Parámetros recomendados |
| :--- | :--- | :--- |
| `abyss_smoke` | Volumen 3D denso con iluminación lateral y auto-sombreado interno (self-shadowing) evolucionando en 16/64 cuadros | `grid=4`, `size=1024`, `samples=24`, `color_mode="colored"\|"tintable"`, `primary_color`, `secondary_color`, `density=14.0`, `turbulence=0.65`, `seed=42` |
| `energy_vortex` | Remolino volumétrico 3D con núcleo brillante emisivo y disipación en volutas espirales | `grid=4`, `size=1024`, `samples=24`, `primary_color`, `secondary_color`, `swirl=2.8`, `emission_strength=9.0`, `seed=42` |
| `ground_fissure_pbr` | Plano desplazado con grietas reales esculpidas, luz cenital rasante y núcleo emisivo abriéndose cuadro a cuadro | `grid=4`, `size=1024`, `samples=24`, `primary_color`, `accent_color`, `branch_count=8`, `crack_width=0.055`, `glow_intensity=6.5`, `seed=42` |

Úsalo cuando necesites volumen 3D real, sombras internas o relieve PBR imposible de lograr con ruido 2D en CPU (`textures`).

### F. Audio cinematográfico procedural (`"generator": "audio"`)
Declara efectos de sonido en el array opcional `"audio"` de `manifest.json`. Genera `.ogg` Vorbis a `44100 Hz` en `effects/<nombre_efecto>/audio/<nombre>.ogg` (100% NumPy determinista por `seed`, normalizado a `-1 dBFS` sin clipping y con fades suaves; con fallback limpio a `.wav`), listos para subirse como `assetType = "Audio"` en Roblox Open Cloud y compilarse en `ASSETS.audio` dentro de `Main.lua`. Despacha mediante `params["pattern"]`:

| `pattern` | Uso cinematográfico | Parámetros principales (por defecto) |
| :--- | :--- | :--- |
| `sub_drop` | Impacto sub-grave cinematográfico (`42–75 Hz` con caída exponencial de pitch, transiente seco y cola oscura) | `duration=2.4`, `start_hz=74.0`, `end_hz=42.0`, `seed=42` |
| `horror_riser` | Tensión ascendente disonante (tritono + parciales inarmónicos + ruido multibanda abriéndose hacia el clímax) | `duration=3.5`, `base_hz=98.0`, `intensity=0.9`, `seed=42` |
| `heartbeat_loop` | Latido denso y pesado (`lub-dub` sub-grave) en bucle limpio sin clics para fases de lentitud / terror | `bpm=64.0`, `beats=4`, `duration` (opcional), `seed=42` |
| `wood_creak` | Crujido orgánico seco de madera/bisagra/articulaciones mediante impulsos stick-slip resonantes | `duration=1.5`, `resonance_hz=310.0`, `creak_density=1.0`, `seed=42` |
| `thread_snap` | Chasquido metálico afilado y tenso para amarre de hilos del cuerpo espiritual o cortes secos | `duration=0.65`, `tension_hz=660.0`, `seed=42` |

### Ejemplo válido de `effects/<nombre_efecto>/manifest.json`
```json
{
  "name": "abyss_dragon_strike",
  "version": "0.1.0",
  "meshes": [
    {
      "name": "impact_ring",
      "generator": "meshes",
      "params": { "shape": "shockwave_ring", "inner_radius": 1.6, "outer_radius": 4.2, "height": 0.7, "segments": 36 },
      "output": "meshes/impact_ring.obj",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    },
    {
      "name": "shadow_tendrils",
      "generator": "blender_meshes",
      "params": { "shape": "organic_tendrils", "count": 6, "length": 6.5, "thickness": 0.25, "twist": 2.0, "curl": 0.9, "material_preset": "obsidian_veins", "target_size_studs": 24.0, "seed": 42, "max_triangles": 7000 },
      "output": "meshes/shadow_tendrils.glb",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    },
    {
      "name": "dragon_head",
      "generator": "ai_mesh",
      "params": { "prompt": "stylized roaring obsidian dragon head, sharp anime silhouette, VFX sculpture", "max_triangles": 7500, "target_size_studs": 18.0, "pivot": "center", "seed": 7, "provider": "remote" },
      "output": "meshes/dragon_head.glb",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    }
  ],
  "textures": [
    {
      "name": "slash_flipbook",
      "kind": "flipbook",
      "generator": "textures",
      "params": { "pattern": "evolving_slash", "size": 1024, "grid": 4, "color_mode": "colored", "primary_color": "#FFF2A6", "secondary_color": "#D93800", "seed": 42 },
      "output": "textures/slash_flipbook.png",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    },
    {
      "name": "ribbon_trail",
      "kind": "texture",
      "generator": "textures",
      "params": { "pattern": "wispy_trail", "size": 1024, "grid": 1, "color_mode": "tintable", "waves": 3, "seed": 19 },
      "output": "textures/ribbon_trail.png",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    }
  ],
  "audio": [
    {
      "name": "climax_sub_drop",
      "generator": "audio",
      "params": { "pattern": "sub_drop", "duration": 2.4, "start_hz": 74.0, "end_hz": 42.0, "seed": 42 },
      "output": "audio/climax_sub_drop.ogg",
      "generator_hash": null,
      "asset_id": null,
      "uploaded_hash": null
    }
  ]
}
```

---

## 3. Flujo obligatorio paso a paso

Sigue estos 5 pasos en orden al crear un efecto nuevo (si es la primera vez en la sesión, ejecuta primero `python -m vfxcli doctor --check-remote` para saber qué backends están activos):

### Paso 1: Planificar con el Story Method (antes de generar archivos)
Redacta primero un plan conciso y explícito con:
1. **Resumen y silueta**: qué ocurre físicamente y qué formas 3D (`meshes`/`blender_meshes`/`ai_mesh`) + 2D dominan la lectura en pantalla.
2. **Línea de tiempo en segundos** (las 4 fases):
   - `Anticipation` (ej. `0.00s`): aviso visual, carga/reunión de energía.
   - `Tension` (ej. `0.14s`): compresión breve o pausa dramática antes del golpe.
   - `Climax` (ej. `0.26s`): estallido principal y liberación de silueta.
   - `Aftermath` (ej. `0.62s` – `Lifetime ~2.60s`): brasas, humo residual, grietas que se enfrían y limpieza con `Debris`.
3. **Roles de color**:
   - Color base/primario (cuerpo principal) y secundario (sombras/enfriamiento/ambiente).
   - **Color de acento reservado exclusivamente para el `Climax`**: elige un color de alto contraste (ej. núcleo blanco-cian en un ataque rojo/naranja, o destello magenta en un impacto dorado) y no lo gastes en `Anticipation` ni `Aftermath`.
4. **Regla de impacto x5**: diseña el `Climax` para que golpee ~5 veces más fuerte que `Anticipation`/`Tension` combinando pico de `PointLight`, pulso de cámara (`FieldOfView`), `:Emit()` multiplicado, expansión rápida de mallas 3D y encendido de `Beam`s.

### Paso 2: Inicializar y poblar `manifest.json`
1. Ejecuta `python -m vfxcli init <nombre_efecto>`.
2. Edita `effects/<nombre_efecto>/manifest.json` combinando el generador de malla adecuado (`meshes`, `blender_meshes` o `ai_mesh`) con **flipbooks evolutivos** (`generator: "textures"`, `kind: "flipbook"`, `grid: 4` u `8`) y, si aplica trayectoria, una textura `wispy_trail` (`kind: "texture"`, `grid: 1`).
3. **Nunca** dependas de una sola imagen estática plana para explosiones, cortes o grietas: combina geometría + flipbooks con evolución real cuadro a cuadro.

### Paso 3: Hornear (`bake`) e inspeccionar visualmente los PNG
1. Ejecuta `python -m vfxcli bake <nombre_efecto>` (añade `--remote` si deseas forzar el GPU Worker para `blender_meshes`/`ai_mesh`).
2. **Inspecciona visualmente cada PNG** en `effects/<nombre_efecto>/textures/` (usando `read_file`) **antes de subirlo**:
   - Verifica evolución real entre los primeros cuadros, los intermedios y los finales.
   - Verifica transparencia limpia en los bordes de cada celda (sin recortes bruscos ni sangrado).
   - Verifica contraste de luminancia (en `tintable`) o transición de color (en `colored`).
3. Si algún asset no cumple la intención visual, ajusta solo sus parámetros y corre `python -m vfxcli bake <nombre_efecto> --only <nombre_asset>` hasta aprobarlo.

### Paso 4: Validar credenciales y subir a Roblox Open Cloud
1. Comprueba con `python -m vfxcli doctor` si existen `ROBLOX_API_KEY` y `ROBLOX_CREATOR_ID` en las variables de entorno o en `.env` (toma `.env.example` como referencia; nunca imprimas secretos).
2. **Si existen las credenciales**:
   - Ejecuta `python -m vfxcli upload <nombre_efecto>`.
   - Confirma que `manifest.json` actualizó `asset_id` (`rbxassetid://...`) y `uploaded_hash`.
3. **Si faltan credenciales**:
   - Ejecuta `python -m vfxcli upload <nombre_efecto> --dry-run`.
   - Avisa claramente al usuario qué variables faltan (`ROBLOX_API_KEY` y/o `ROBLOX_CREATOR_ID`, indicando que puede copiar `.env.example` a `.env`).
   - **Continúa igualmente con el Paso 5** para dejar listo el efecto en Luau y Studio con placeholders `"rbxassetid://0"` listos para sustituir en cuanto suba los assets.

### Paso 5: Compilar Luau, personalizar y probar en Roblox Studio vía MCP
1. Ejecuta `python -m vfxcli build-luau <nombre_efecto>`.
   - Genera `effects/<nombre_efecto>/luau/Main.lua` y `effects/<nombre_efecto>/luau/Preview.client.lua`.
2. **Personaliza `Main.lua`** según el Story Method del Paso 1:
   - Ajusta `TIMINGS`, `ColorSequence` de los `ParticleEmitter`/`Beam`, colores e intensidades de `PointLight` (reservando el color de acento para `Climax`), escalas/rotaciones/tweens de mallas y cantidades de `:Emit()`.
   - Mantén intactas las funciones públicas `Main.Play(originCFrame, targetCFrame)` y `Main.Cleanup()`.
3. **Inyecta en Roblox Studio usando el MCP de Roblox Studio**:
   - Comprueba el estado de Studio (`get_studio_state`) y carga las skills de Roblox si aplica (`list_roblox_skills` / `get_roblox_skill`).
   - Inyecta `Main.lua` como `ModuleScript` en **`ReplicatedStorage/VFX/<nombre_efecto>/Main`** mediante `execute_luau`.
   - Inyecta `Preview.client.lua` como `LocalScript` en **`StarterPlayer/StarterPlayerScripts`** (ej. `Preview_<nombre_efecto>`).
   - **Verificación obligatoria de mallas `.glb` subidas por Open Cloud (`MeshPart` / `Model`)**:
     `vfxcli upload` sube los `.glb` (tanto convertidos desde `.obj` como directos de `blender_meshes`/`ai_mesh`) con `assetType = "Model"`. En Roblox Studio, un `Model` ID de Open Cloud contiene un `MeshPart` hijo (y no siempre renderiza si se asigna directamente a `SpecialMesh.MeshId`). Al inyectar mallas subidas:
     - Verifica el asset con `insert_asset` (o `InsertService:LoadAsset(assetId)` en `execute_luau`) e inspecciona la jerarquía con `inspect_instance` para localizar el `MeshPart` real dentro del `Model`.
     - Usa ese `MeshPart` pre-cargado como plantilla clonable dentro de `ReplicatedStorage/VFX/<nombre_efecto>/Meshes/<nombre>` o extrae su `MeshPart.MeshId` real para asignarlo en `Main.lua`.
4. **Prueba interactiva con la tecla `F`**:
   - Inicia Play (`start_stop_play`), dispara el efecto con `F` (`user_keyboard_input`), revisa `get_console_output` y valida visualmente las 4 fases con `screen_capture` o `video_capture`.

---

## 4. Regla de iteración quirúrgica (CRÍTICA)

Cuando el usuario pida corregir un detalle puntual de un efecto ya existente (por ejemplo: *"haz los zarcillos más delgados"*, *"cambia el prompt del dragón"*, *"las chispas se apagan muy rápido"*):

1. **Toca únicamente lo solicitado**:
   - Si el cambio es de geometría o textura: edita **únicamente** los `params` de ese asset en `effects/<nombre_efecto>/manifest.json`.
   - Ejecuta **exclusivamente**:
     ```powershell
     python -m vfxcli bake <nombre_efecto> --only <nombre_asset> [--remote]
     ```
   - Inspecciona visualmente solo ese PNG (si es textura).
   - Si hay credenciales, sube **exclusivamente** ese asset:
     ```powershell
     python -m vfxcli upload <nombre_efecto> --only <nombre_asset>
     ```
2. **No destruyas personalizaciones en `Main.lua`**:
   - Recuerda que `python -m vfxcli build-luau <nombre_efecto>` regenera `Main.lua` desde la plantilla base y sobrescribe ediciones manuales.
   - Si `Main.lua` ya fue personalizado con el Story Method, **actualiza únicamente** el `id` (o el ajuste específico de timing/color/escala) en `effects/<nombre_efecto>/luau/Main.lua` y sincronízalo en `ReplicatedStorage/VFX/<nombre_efecto>/Main` en Studio, sin tocar el resto de mallas, texturas ni tiempos que ya funcionan bien.
   - Si la malla modificada es un `.glb` subido como `Model`, repite la verificación de `MeshPart`/`Model` solo para esa malla.

---

## 5. Estándar Cinematográfico 100/100 (Cutscenes y Dominios)

Toda cinemática, expansión de dominio o habilidad épica inyectada en Roblox Studio vía MCP **debe cumplir obligatoriamente** estos 5 pilares para alcanzar calidad cinematográfica real:

1. **Iluminación `Future` con sombras direccionales reales:**
   - Configura explícitamente `Lighting.Technology = Enum.Technology.Future` y `Lighting.GlobalShadows = true` vía MCP en el lugar (nunca dejes `Voxel` ni `ShadowMap`).
   - Reduce `Ambient` y `OutdoorAmbient` a valores muy oscuros durante la escena y modela las siluetas con `SpotLight`s direccionales con `Shadows = true` (contraluz / *rim light* recortando la figura y foco cenital dramático aprovechando los Normal Maps PBR de las mallas).

2. **Cámara con física `Spring` + Curvas Bézier:**
   - **Prohibido** usar `CFrame:Lerp` lineal plano o interpolaciones robóticas para la cámara cinematográfica.
   - Implementa un **resorte amortiguado (*Spring Damper*)** para *trauma shake*, pulso orgánico de respiración, retroceso de impacto e inercia suave entre cortes, combinado con **curvas Bézier** cúbicas/cuadráticas y easing `Cubic`/`Exponential` para los recorridos de posición y mirada (`lookAt`).

3. **Hitstop + Impact Frames:**
   - En el impacto principal y en los amarres críticos de tensión, aplica un **congelamiento breve (*Hitstop* de `0.08–0.12s`)** acompañado de **2 a 3 *Impact Frames* (`~0.04s` cada uno)** alternando contraste extremo, inversión/monocromo carmesí en `ColorCorrectionEffect` y líneas radiales de tensión (*speed/impact lines*) en `ScreenGui`.

4. **`AudioController` con efecto de Lentitud (oído ahogado):**
   - Reproduce los SFX generados por `vfxcli` (`sub_drop`, `horror_riser`, `heartbeat_loop`, `wood_creak`, `thread_snap`) sincronizados con cada fase desde un módulo `AudioController` dedicado.
   - Durante fases de terror psicológico o lentitud temporal, inyecta en `SoundService` un `EqualizerSoundEffect` (`HighGain = -80`, `MidGain = -25`) junto con un `ReverbSoundEffect` para simular oído ahogado/presión ambiental, y garantiza restaurar y eliminar ambos efectos al 100% dentro de `Cleanup()`.

5. **Precarga real de `MeshPart` en `ReplicatedStorage`:**
   - En Roblox, `InsertService:LoadAsset()` falla en `LocalScript` y `SpecialMesh.MeshId` no renderiza IDs de tipo `Model`.
   - Al inyectar en Studio vía MCP, inserta los modelos `.glb` subidos y guarda los **`MeshPart` reales** directamente dentro de **`ReplicatedStorage/VFX/<efecto>/Assets`** conservando intactos sus hijos `SurfaceAppearance` PBR (ColorMap, RoughnessMap, NormalMap y AlphaMode), de modo que el cliente los clone en tiempo real al instante sin errores de red ni piezas invisibles.

6. **Avatar del jugador 100% intacto (Regla estricta en Fases 3 y 4):**
   - **JAMÁS** reemplaces el avatar de Roblox del jugador por un modelo humano realista ni alteres permanentemente su apariencia.
   - En el Look-Dev Stage y pruebas de Studio usa siempre un **rig clásico de Roblox sin modificar** (compatible con R15 y R6), aplicando únicamente `Attachment`s temporales, manipulación reversible de `Motor6D` y restauración total en `Cleanup()`.
