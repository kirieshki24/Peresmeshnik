from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

from peresmeshnik.audio import Audio

KEY = 0x5045524553
FRAME = 1024
HOP = 512
BINS = slice(20, 300)
CHIP_FRAMES = 4
STRENGTH = 0.08
DETECTION_THRESHOLD = 4.0
NOTICE = "Синтезированная речь (Peresmeshnik, AI-generated speech)"


@dataclass(frozen=True)
class WatermarkCheck:
    detected: bool
    score: float


def _pattern(frames: int) -> np.ndarray:
    chips = -(-frames // CHIP_FRAMES)
    bins = BINS.stop - BINS.start
    values = np.random.default_rng(KEY).integers(0, 2, size=(chips, bins)) * 2 - 1
    return np.repeat(values, CHIP_FRAMES, axis=0)[:frames].T


def embed_watermark(audio: Audio) -> Audio:
    _, _, spectrum = stft(audio.samples, nperseg=FRAME, noverlap=FRAME - HOP)
    spectrum[BINS] *= np.exp(STRENGTH * _pattern(spectrum.shape[1]))
    _, samples = istft(spectrum, nperseg=FRAME, noverlap=FRAME - HOP)
    marked = samples[: len(audio.samples)]
    peak = float(np.abs(marked).max())
    if peak > 1.0:
        marked = marked / peak
    return Audio(marked.astype(np.float32), audio.sample_rate)


def detect_watermark(audio: Audio) -> WatermarkCheck:
    _, _, spectrum = stft(audio.samples, nperseg=FRAME, noverlap=FRAME - HOP)
    level = np.log(np.abs(spectrum[BINS]) + 1e-7)
    smooth = (np.roll(level, 1, axis=0) + np.roll(level, -1, axis=0)) / 2
    residual = np.clip(level - smooth, -2, 2)
    correlation = residual * _pattern(level.shape[1])
    score = float(correlation.mean() / (correlation.std() / np.sqrt(correlation.size) + 1e-12))
    return WatermarkCheck(score > DETECTION_THRESHOLD, round(score, 2))


def save_marked_wav(path: str | Path, audio: Audio, engine: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(path, "w", samplerate=audio.sample_rate, channels=1, subtype="PCM_16") as file:
        file.title = NOTICE
        file.software = f"Peresmeshnik / {engine}"
        file.comment = NOTICE
        file.date = datetime.now(UTC).strftime("%Y-%m-%d")
        file.write(audio.samples)
    return path
