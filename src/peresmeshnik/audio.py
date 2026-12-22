from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf

from peresmeshnik.errors import InvalidAudioError

EPS = 1e-10
MIN_LUFS_DURATION_S = 0.4


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    def resampled(self, sample_rate: int) -> Audio:
        if sample_rate == self.sample_rate:
            return self
        converted = librosa.resample(self.samples, orig_sr=self.sample_rate, target_sr=sample_rate, res_type="soxr_hq")
        return Audio(converted.astype(np.float32), sample_rate)

    def head(self, seconds: float) -> Audio:
        return Audio(self.samples[: round(seconds * self.sample_rate)], self.sample_rate)


def load_audio(source: str | Path | BinaryIO) -> Audio:
    try:
        samples, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError) as error:
        raise InvalidAudioError("Не удалось прочитать аудио: поддерживаются WAV, MP3, OGG и FLAC") from error
    mono = samples.mean(axis=1)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise InvalidAudioError("Аудиофайл пуст или повреждён")
    if rms(mono) < 1e-5:
        raise InvalidAudioError("Аудиофайл содержит только тишину")
    return Audio(mono, sample_rate)


def save_wav(path: str | Path, audio: Audio) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio.samples, audio.sample_rate, subtype="PCM_16")
    return path


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)) + EPS**2))


def normalize_loudness(audio: Audio, target_lufs: float, peak_limit: float) -> Audio:
    if audio.duration_s < MIN_LUFS_DURATION_S:
        return audio
    loudness = pyloudnorm.Meter(audio.sample_rate).integrated_loudness(audio.samples.astype(np.float64))
    if not np.isfinite(loudness):
        return audio
    gain = 10 ** ((target_lufs - loudness) / 20)
    peak = float(np.abs(audio.samples).max()) * gain
    if peak > peak_limit:
        gain *= peak_limit / peak
    return Audio((audio.samples * gain).astype(np.float32), audio.sample_rate)


def mix_at_snr(speech: Audio, noise: Audio, snr_db: float, peak_limit: float = 0.97) -> Audio:
    noise = noise.resampled(speech.sample_rate)
    if len(noise.samples) < len(speech.samples):
        repeats = -(-len(speech.samples) // len(noise.samples))
        noise = Audio(np.tile(noise.samples, repeats), noise.sample_rate)
    segment = noise.samples[: len(speech.samples)]
    gain = rms(speech.samples) / (rms(segment) * 10 ** (snr_db / 20))
    mixture = speech.samples + gain * segment
    peak = float(np.abs(mixture).max())
    if peak > peak_limit:
        mixture = mixture * (peak_limit / peak)
    return Audio(mixture.astype(np.float32), speech.sample_rate)


def si_sdr(estimate: np.ndarray, target: np.ndarray) -> float:
    size = min(len(estimate), len(target))
    estimate = estimate[:size].astype(np.float64) - estimate[:size].mean()
    target = target[:size].astype(np.float64) - target[:size].mean()
    projection = (estimate @ target) / (target @ target + EPS) * target
    residual = estimate - projection
    return float(10 * np.log10((projection @ projection + EPS) / (residual @ residual + EPS)))
