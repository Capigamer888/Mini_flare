"""Generador procedural de audio cinematográfico para VFX en Roblox (.ogg Vorbis / .wav).

Sintetiza efectos de sonido deterministas en NumPy normalizados a -1 dBFS sin clipping
y con envolventes limpias para evitar clics:
- ``sub_drop``: impacto cinematográfico sub-grave (42–75 Hz) con caída exponencial.
- ``horror_riser``: tensión ascendente disonante con tonos inarmónicos/tritono y ruido filtrado.
- ``heartbeat_loop``: latido denso ``lub-dub`` en bucle limpio a BPM configurable.
- ``wood_creak``: crujido orgánico seco de madera/bisagra/articulación mediante impulsos resonantes.
- ``thread_snap``: chasquido metálico afilado y tenso para hilos de marioneta o cortes rápidos.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable
import wave

import numpy as np

try:
    import soundfile as sf  # type: ignore[import-untyped]
except ImportError:
    sf = None  # type: ignore[assignment]

DEFAULT_SAMPLE_RATE = 44100
TARGET_PEAK_DBFS = -1.0
TARGET_PEAK_LINEAR = 10.0 ** (TARGET_PEAK_DBFS / 20.0)


# ---------------------------------------------------------------------------
# Utilidades DSP 100% NumPy
# ---------------------------------------------------------------------------


def _as_float(params: dict[str, Any], key: str, default: float, *, min_value: float | None = None, max_value: float | None = None) -> float:
    raw = params.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"El parámetro '{key}' debe ser numérico; se recibió {raw!r}.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"El parámetro '{key}' debe ser finito.")
    if min_value is not None and value < min_value:
        raise ValueError(f"El parámetro '{key}' debe ser >= {min_value}; se recibió {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"El parámetro '{key}' debe ser <= {max_value}; se recibió {value}.")
    return value


def _as_int(params: dict[str, Any], key: str, default: int, *, min_value: int | None = None, max_value: int | None = None) -> int:
    raw = params.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"El parámetro '{key}' debe ser un entero; se recibió {raw!r}.")
    if min_value is not None and raw < min_value:
        raise ValueError(f"El parámetro '{key}' debe ser >= {min_value}; se recibió {raw}.")
    if max_value is not None and raw > max_value:
        raise ValueError(f"El parámetro '{key}' debe ser <= {max_value}; se recibió {raw}.")
    return raw


def _fft_filter(
    signal: np.ndarray,
    sample_rate: int,
    *,
    low_hz: float | None = None,
    high_hz: float | None = None,
    slope: float = 4.0,
) -> np.ndarray:
    """Filtro pasa-altos / pasa-bajos / pasa-banda suave en frecuencia con FFT."""
    n = int(signal.shape[0])
    if n == 0:
        return signal.astype(np.float64, copy=True)

    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    gain = np.ones_like(freqs, dtype=np.float64)

    if low_hz is not None and low_hz > 0.0:
        ratio = freqs / max(low_hz, 1e-6)
        hp = (ratio**slope) / (1.0 + ratio**slope)
        hp[0] = 0.0
        gain *= hp

    if high_hz is not None and high_hz > 0.0:
        ratio = freqs / max(high_hz, 1e-6)
        lp = 1.0 / (1.0 + ratio**slope)
        gain *= lp

    spectrum = np.fft.rfft(signal.astype(np.float64))
    filtered = np.fft.irfft(spectrum * gain, n=n)
    return filtered


def _apply_fades(
    signal: np.ndarray,
    sample_rate: int,
    *,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 40.0,
) -> np.ndarray:
    """Aplica fade-in y fade-out de coseno elevado para eliminar clics en extremos."""
    out = signal.astype(np.float64, copy=True)
    n = out.shape[0]
    if n == 0:
        return out

    fade_in_samples = min(n // 2, max(0, int(round(sample_rate * fade_in_ms / 1000.0))))
    if fade_in_samples > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_samples, dtype=np.float64)))
        out[:fade_in_samples] *= ramp_in

    fade_out_samples = min(n // 2, max(0, int(round(sample_rate * fade_out_ms / 1000.0))))
    if fade_out_samples > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_samples, dtype=np.float64)))
        out[-fade_out_samples:] *= ramp_out

    return out


def _normalize_dbfs(signal: np.ndarray, target_peak: float = TARGET_PEAK_LINEAR) -> np.ndarray:
    """Elimina DC offset, aplica compresión suave de picos y normaliza a -1 dBFS."""
    out = np.nan_to_num(signal.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if out.size == 0:
        return out.astype(np.float32)

    out -= float(np.mean(out))
    peak = float(np.max(np.abs(out)))
    if peak <= 1e-12:
        return np.zeros_like(out, dtype=np.float32)

    # Normalización previa + saturación ligera para evitar overshoot tras compresión Vorbis.
    out = out / peak
    out = np.tanh(out * 1.15) / math.tanh(1.15)

    final_peak = float(np.max(np.abs(out)))
    if final_peak > 1e-12:
        out = out * (target_peak / final_peak)

    out = np.clip(out, -target_peak, target_peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Patrones de audio cinematográfico
# ---------------------------------------------------------------------------


def synth_sub_drop(params: dict[str, Any], sample_rate: int) -> np.ndarray:
    """Impacto cinematográfico sub-grave (42–75 Hz) con caída exponencial y cola oscura."""
    duration = _as_float(params, "duration", 2.4, min_value=0.3, max_value=12.0)
    start_hz = _as_float(params, "start_hz", 74.0, min_value=42.0, max_value=140.0)
    end_hz = _as_float(params, "end_hz", 42.0, min_value=24.0, max_value=start_hz)
    seed = _as_int(params, "seed", 42)
    rng = np.random.default_rng(seed)

    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    # Caída exponencial de pitch con integración analítica de fase.
    drop_tau = max(0.18, duration * 0.24)
    phase = 2.0 * math.pi * (
        end_hz * t + (start_hz - end_hz) * drop_tau * (1.0 - np.exp(-t / drop_tau))
    )
    sub_env = (1.0 - np.exp(-t / 0.006)) * np.exp(-t / max(0.45, duration * 0.42))
    sub_body = (
        np.sin(phase)
        + 0.24 * np.sin(2.0 * phase + 0.15) * np.exp(-t / max(0.18, duration * 0.18))
        + 0.10 * np.sin(3.0 * phase) * np.exp(-t / 0.12)
    ) * sub_env

    # Transiente seco inicial (golpe de pecho + crujido medio breve).
    kick_tau = 0.022
    kick_phase = 2.0 * math.pi * (
        58.0 * t + (190.0 - 58.0) * kick_tau * (1.0 - np.exp(-t / kick_tau))
    )
    kick_punch = 0.65 * np.sin(kick_phase) * np.exp(-t / 0.045)

    raw_noise = rng.standard_normal(n)
    transient_crack = (
        0.55
        * _fft_filter(raw_noise, sample_rate, low_hz=180.0, high_hz=2600.0, slope=3.0)
        * np.exp(-t / 0.018)
    )

    # Cola atmosférica oscura reverberante.
    tail_noise = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=36.0, high_hz=240.0, slope=4.0)
    tail_env = (1.0 - np.exp(-t / 0.05)) * np.exp(-t / max(0.55, duration * 0.55))
    dark_drone = (
        0.16 * np.sin(2.0 * math.pi * (end_hz * 1.5) * t + 0.4)
        + 0.10 * np.sin(2.0 * math.pi * (end_hz * 1.4142) * t + 1.1)
    ) * tail_env * np.exp(-t / max(0.6, duration * 0.50))

    mix = 0.90 * sub_body + kick_punch + transient_crack + 0.42 * tail_noise * tail_env + dark_drone
    mix = _apply_fades(mix, sample_rate, fade_in_ms=2.5, fade_out_ms=min(180.0, duration * 150.0))
    return _normalize_dbfs(mix)


def synth_horror_riser(params: dict[str, Any], sample_rate: int) -> np.ndarray:
    """Tensión ascendente disonante con tritono/inarmónicos y ruido filtrado abriéndose."""
    duration = _as_float(params, "duration", 3.5, min_value=0.5, max_value=15.0)
    base_hz = _as_float(params, "base_hz", 98.0, min_value=40.0, max_value=440.0)
    intensity = _as_float(params, "intensity", 0.9, min_value=0.1, max_value=1.5)
    seed = _as_int(params, "seed", 42)
    rng = np.random.default_rng(seed)

    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    u = t / duration
    swell = (u**1.65) * (0.25 + 0.75 * intensity)

    # Capas disonantes (fundamental, segunda menor, tritono, inarmónicos metálicos).
    ratios_and_slides = (
        (1.000, 0.22, 0.34),
        (1.059, 0.31, 0.22),  # semitono inquietante
        (1.414, 0.42, 0.30),  # tritono
        (2.117, 0.58, 0.20),  # parcial inarmónico tenso
        (2.971, 0.78, 0.14),  # brillo metálico agudo
    )
    tonal = np.zeros(n, dtype=np.float64)
    for idx, (ratio, slide, weight) in enumerate(ratios_and_slides):
        f0 = base_hz * ratio
        # Frecuencia instantánea creciendo exponencialmente hacia el clímax.
        inst_freq = f0 * (1.0 + slide * (u**1.8))
        # Vibrato nervioso que se acelera al acercarse al final.
        trem_phase = 2.0 * math.pi * (2.5 + 4.5 * u) * t + idx * 0.9
        inst_freq = inst_freq * (1.0 + 0.008 * (u**1.5) * np.sin(trem_phase))
        phase = 2.0 * math.pi * np.cumsum(inst_freq) / sample_rate + rng.uniform(0.0, 2.0 * math.pi)
        layer_gain = weight * (0.15 + 0.85 * (u ** (1.2 + 0.35 * idx)))
        tonal += layer_gain * np.sin(phase)

    # Ruido multibanda que se abre progresivamente de grave a agudo hacia el clímax.
    noise_low = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=45.0, high_hz=260.0, slope=4.0)
    noise_mid = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=260.0, high_hz=1450.0, slope=4.0)
    noise_high = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=1450.0, high_hz=6800.0, slope=4.0)

    noise_sweep = (
        0.50 * noise_low * (0.30 + 0.70 * u)
        + 0.65 * noise_mid * (u**1.8)
        + 0.75 * noise_high * (u**3.2)
    )

    # Pulso subyacente de tensión acelerándose sutilmente.
    pulse = 0.82 + 0.18 * np.sin(2.0 * math.pi * (1.5 * t + 1.8 * (t**2) / duration))

    mix = (0.78 * tonal + 0.68 * noise_sweep) * (0.18 + 0.82 * swell) * pulse
    mix = _apply_fades(mix, sample_rate, fade_in_ms=min(80.0, duration * 100.0), fade_out_ms=30.0)
    return _normalize_dbfs(mix)


def synth_heartbeat_loop(params: dict[str, Any], sample_rate: int) -> np.ndarray:
    """Latido denso ``lub-dub`` sub-grave a BPM configurable con bucle exacto sin saltos."""
    bpm = _as_float(params, "bpm", 64.0, min_value=30.0, max_value=180.0)
    beats = _as_int(params, "beats", 4, min_value=1, max_value=32)
    seed = _as_int(params, "seed", 42)
    rng = np.random.default_rng(seed)

    period = 60.0 / bpm
    if "duration" in params and params["duration"] is not None:
        req_dur = _as_float(params, "duration", beats * period, min_value=0.4, max_value=20.0)
        beats = max(1, int(round(req_dur / period)))

    total_duration = beats * period
    n = max(1, int(round(total_duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / sample_rate

    def _thump_at(local_t: np.ndarray, start_hz: float, end_hz: float, tau: float, amp: float) -> np.ndarray:
        active = local_t >= 0.0
        dt = np.where(active, local_t, 0.0)
        f_tau = tau * 0.45
        phase = 2.0 * math.pi * (
            end_hz * dt + (start_hz - end_hz) * f_tau * (1.0 - np.exp(-dt / f_tau))
        )
        env = (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / tau)
        body = (np.sin(phase) + 0.22 * np.sin(2.0 * phase)) * env
        return np.where(active, amp * body, 0.0)

    signal = np.zeros(n, dtype=np.float64)
    dub_offset = min(0.32, max(0.16, period * 0.27))

    # Evaluar en modo circular (incluyendo ciclo previo) para transición perfecta de fin -> inicio.
    for beat_idx in range(-1, beats):
        beat_start = beat_idx * period
        # Leve variación orgánica determinista manteniendo el primer y último ciclo consistentes.
        amp_scale = 1.0 + (0.04 * math.sin(beat_idx * 1.7 + seed))
        lub = _thump_at(t - beat_start, start_hz=64.0, end_hz=33.0, tau=0.085, amp=1.00 * amp_scale)
        dub = _thump_at(t - (beat_start + dub_offset), start_hz=78.0, end_hz=42.0, tau=0.068, amp=0.72 * amp_scale)
        signal += lub + dub

    # Cama oscura estrictamente periódica (armónicos enteros de 1/total_duration -> bucle perfecto).
    f_fund = 1.0 / total_duration
    bed = np.zeros(n, dtype=np.float64)
    for k in range(max(1, int(35.0 / f_fund)), max(2, int(95.0 / f_fund))):
        phase_k = rng.uniform(0.0, 2.0 * math.pi)
        amp_k = rng.uniform(0.2, 1.0) / math.sqrt(k)
        bed += amp_k * np.sin(2.0 * math.pi * k * f_fund * t + phase_k)
    bed_max = float(np.max(np.abs(bed))) if bed.size else 1.0
    if bed_max > 1e-12:
        bed = (bed / bed_max) * 0.14

    mix = signal + bed

    # Emparejamiento suave de frontera (2 ms) para garantizar cero clics al loopear.
    seam = min(n // 16, max(4, int(round(sample_rate * 0.002))))
    if seam > 1:
        blend = np.linspace(0.0, 1.0, seam, dtype=np.float64)
        edge_avg = 0.5 * (mix[:seam] + mix[-seam:])
        mix[:seam] = mix[:seam] * blend + edge_avg * (1.0 - blend)
        mix[-seam:] = mix[-seam:] * (1.0 - blend) + edge_avg * blend

    return _normalize_dbfs(mix)


def synth_wood_creak(params: dict[str, Any], sample_rate: int) -> np.ndarray:
    """Crujido orgánico seco de madera/bisagra mediante impulsos stick-slip resonantes."""
    duration = _as_float(params, "duration", 1.5, min_value=0.25, max_value=8.0)
    resonance_hz = _as_float(params, "resonance_hz", 310.0, min_value=120.0, max_value=1200.0)
    creak_density = _as_float(params, "creak_density", 1.0, min_value=0.3, max_value=2.5)
    seed = _as_int(params, "seed", 42)
    rng = np.random.default_rng(seed)

    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    # Tren de impulsos irregulares simulando fricción stick-slip (lento -> rápido -> trabado).
    excitation = np.zeros(n, dtype=np.float64)
    cursor = 0.03
    while cursor < duration - 0.06:
        progress = cursor / duration
        # Dos racimos naturales de crujido con pausa tensa intermedia.
        cluster_weight = (
            math.exp(-((progress - 0.28) / 0.19) ** 2)
            + 0.88 * math.exp(-((progress - 0.72) / 0.17) ** 2)
        )
        if cluster_weight > 0.12:
            idx = int(round(cursor * sample_rate))
            if 0 <= idx < n:
                amp = cluster_weight * rng.uniform(0.45, 1.0)
                sign = 1.0 if rng.random() > 0.35 else -1.0
                # Impulso micro-ensanchado (0.4 ms) para textura de madera seca.
                pulse_len = min(n - idx, max(4, int(sample_rate * 0.00045)))
                pt = np.arange(pulse_len, dtype=np.float64) / pulse_len
                excitation[idx : idx + pulse_len] += sign * amp * np.sin(math.pi * pt)

        base_step = (0.011 + 0.020 * (1.0 - min(1.0, cluster_weight))) / creak_density
        cursor += base_step * rng.uniform(0.55, 1.55)

    # Banco de modos resonantes de madera/cofre (convolución eficiente en dominio FFT).
    ir_len = min(n, int(round(sample_rate * 0.095)))
    ir_t = np.arange(ir_len, dtype=np.float64) / sample_rate
    body_ir = np.zeros(ir_len, dtype=np.float64)
    modal_specs = (
        (1.00, 0.032, 1.00),
        (1.48, 0.026, 0.82),
        (2.14, 0.021, 0.70),
        (2.91, 0.017, 0.56),
        (4.12, 0.013, 0.42),
        (5.78, 0.009, 0.28),
        (7.95, 0.007, 0.16),
    )
    for ratio, decay, weight in modal_specs:
        freq = resonance_hz * ratio * rng.uniform(0.96, 1.04)
        if freq < sample_rate * 0.45:
            body_ir += weight * np.sin(2.0 * math.pi * freq * ir_t) * np.exp(-ir_t / decay)

    fft_len = 1 << int(math.ceil(math.log2(n + ir_len)))
    resonated = np.fft.irfft(
        np.fft.rfft(excitation, n=fft_len) * np.fft.rfft(body_ir, n=fft_len),
        n=fft_len,
    )[:n]

    # Raspado seco de superficie siguiendo la envolvente local de impulsos.
    abs_exc = np.abs(excitation)
    win = max(16, int(sample_rate * 0.012))
    env_smooth = np.convolve(abs_exc, np.ones(win, dtype=np.float64) / win, mode="same")
    scrape = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=850.0, high_hz=3800.0, slope=3.0) * env_smooth * 3.2

    mix = _fft_filter(resonated + 0.35 * scrape, sample_rate, low_hz=95.0, high_hz=5200.0, slope=3.0)
    mix = _apply_fades(mix, sample_rate, fade_in_ms=6.0, fade_out_ms=min(75.0, duration * 100.0))
    return _normalize_dbfs(mix)


def synth_thread_snap(params: dict[str, Any], sample_rate: int) -> np.ndarray:
    """Chasquido metálico afilado y tenso para hilos de marioneta o cortes eléctricos."""
    duration = _as_float(params, "duration", 0.65, min_value=0.15, max_value=4.0)
    tension_hz = _as_float(params, "tension_hz", 660.0, min_value=180.0, max_value=2400.0)
    seed = _as_int(params, "seed", 42)
    rng = np.random.default_rng(seed)

    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    # 1) Látigo / chasquido ultrarrápido inicial (0–14 ms).
    crack_noise = _fft_filter(rng.standard_normal(n), sample_rate, low_hz=1600.0, high_hz=12500.0, slope=3.0)
    crack_env = (1.0 - np.exp(-t / 0.0005)) * np.exp(-t / 0.009)
    crack = 1.25 * crack_noise * crack_env

    # 2) Cuerda metálica tensa con inarmonicidad de cable rígido (stiff string) y tirón de pitch.
    pitch_bend = 1.0 + 0.14 * np.exp(-t / 0.018)
    base_phase_unit = 2.0 * math.pi * np.cumsum(tension_hz * pitch_bend) / sample_rate

    stiffness = 0.0045
    wire = np.zeros(n, dtype=np.float64)
    for k in range(1, 10):
        inharmonic = k * math.sqrt(1.0 + stiffness * (k**2))
        if tension_hz * inharmonic >= sample_rate * 0.45:
            break
        decay = max(0.025, (duration * 0.34) / (k**0.72))
        amp = (1.0 / (k**0.82)) * rng.uniform(0.85, 1.15)
        phase_offset = rng.uniform(0.0, 2.0 * math.pi)
        wire += amp * np.sin(inharmonic * base_phase_unit + phase_offset) * np.exp(-t / decay)

    wire *= 1.0 - np.exp(-t / 0.0012)

    # 3) Micro-eco secundario de tensión en un segundo hilo cercano (~38 ms después).
    echo_delay = int(round(sample_rate * rng.uniform(0.028, 0.048)))
    echo = np.zeros(n, dtype=np.float64)
    if echo_delay < n:
        echo[echo_delay:] = 0.28 * crack[: n - echo_delay] + 0.18 * wire[: n - echo_delay]

    mix = 0.85 * crack + 0.72 * wire + echo
    mix = _apply_fades(mix, sample_rate, fade_in_ms=1.0, fade_out_ms=min(55.0, duration * 150.0))
    return _normalize_dbfs(mix)


AUDIO_PATTERNS: dict[str, Callable[[dict[str, Any], int], np.ndarray]] = {
    "sub_drop": synth_sub_drop,
    "horror_riser": synth_horror_riser,
    "heartbeat_loop": synth_heartbeat_loop,
    "wood_creak": synth_wood_creak,
    "thread_snap": synth_thread_snap,
}


def _write_wav_stdlib(samples: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    pcm16 = np.clip(np.round(samples.astype(np.float64) * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return output_path


def write_audio_file(samples: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    """Guarda el audio sintetizado en `.ogg` (Vorbis) vía ``soundfile`` o `.wav` como fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".ogg":
        if sf is not None:
            try:
                sf.write(str(output_path), samples, sample_rate, format="OGG", subtype="VORBIS")
                return output_path
            except Exception:
                # Fallback limpio a .wav si el backend libsndfile del entorno carece de codec OGG.
                fallback_wav = output_path.with_suffix(".wav")
                return _write_wav_stdlib(samples, sample_rate, fallback_wav)
        fallback_wav = output_path.with_suffix(".wav")
        return _write_wav_stdlib(samples, sample_rate, fallback_wav)

    if suffix == ".wav":
        if sf is not None:
            sf.write(str(output_path), samples, sample_rate, format="WAV", subtype="PCM_16")
            return output_path
        return _write_wav_stdlib(samples, sample_rate, output_path)

    raise ValueError(
        f"Formato de salida de audio no soportado por el generador: '{suffix}'. Usa '.ogg' o '.wav'."
    )


def generate(params: dict[str, Any], output_path: Path | str) -> Path:
    """Genera un archivo de audio cinematográfico según ``params['pattern']``."""
    if not isinstance(params, dict):
        raise ValueError("params debe ser un diccionario.")

    pattern = params.get("pattern")
    if not isinstance(pattern, str) or pattern not in AUDIO_PATTERNS:
        supported = ", ".join(sorted(AUDIO_PATTERNS.keys()))
        raise ValueError(
            f"Patrón de audio inválido: {pattern!r}. Patrones disponibles: {supported}."
        )

    sample_rate = _as_int(params, "sample_rate", DEFAULT_SAMPLE_RATE, min_value=8000, max_value=96000)
    samples = AUDIO_PATTERNS[pattern](params, sample_rate)
    return write_audio_file(samples, sample_rate, Path(output_path))
