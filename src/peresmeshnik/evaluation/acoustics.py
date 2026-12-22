from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from peresmeshnik.audio import Audio

ANALYSIS_SAMPLE_RATE = 24000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80
F0_MIN_HZ = 60.0
F0_MAX_HZ = 500.0
LEVEL_FRAME_S = 0.02


@dataclass(frozen=True)
class F0Contour:
    times_s: np.ndarray
    f0_hz: np.ndarray

    @property
    def voiced(self) -> np.ndarray:
        return self.f0_hz[np.isfinite(self.f0_hz)]

    @property
    def median_hz(self) -> float:
        return float(np.median(self.voiced)) if self.voiced.size else float("nan")

    @property
    def spread_semitones(self) -> float:
        if self.voiced.size < 2:
            return float("nan")
        return float(np.std(12 * np.log2(self.voiced / self.median_hz)))


def mel_spectrogram_db(audio: Audio) -> np.ndarray:
    samples = audio.resampled(ANALYSIS_SAMPLE_RATE).samples
    mel = librosa.feature.melspectrogram(
        y=samples, sr=ANALYSIS_SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)


def f0_contour(audio: Audio) -> F0Contour:
    samples = audio.resampled(ANALYSIS_SAMPLE_RATE).samples
    f0, _, _ = librosa.pyin(
        samples, fmin=F0_MIN_HZ, fmax=F0_MAX_HZ, sr=ANALYSIS_SAMPLE_RATE, frame_length=2048, hop_length=HOP_LENGTH
    )
    times = librosa.times_like(f0, sr=ANALYSIS_SAMPLE_RATE, hop_length=HOP_LENGTH)
    return F0Contour(times, f0)


def f0_shift_semitones(reference: F0Contour, synthesized: F0Contour) -> float:
    return float(12 * np.log2(synthesized.median_hz / reference.median_hz))


def speech_to_background_db(audio: Audio) -> float:
    size = round(LEVEL_FRAME_S * audio.sample_rate)
    frames = audio.samples[: len(audio.samples) // size * size].reshape(-1, size)
    levels = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    background, speech = np.percentile(levels, [5, 95])
    return float(speech - background)
