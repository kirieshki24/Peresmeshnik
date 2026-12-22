from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from peresmeshnik.audio import Audio
from peresmeshnik.config import VadConfig

VAD_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@lru_cache(maxsize=1)
def _load_model():
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=False)


def detect_speech(audio: Audio, config: VadConfig) -> list[Segment]:
    from silero_vad import get_speech_timestamps

    samples = torch.from_numpy(audio.resampled(VAD_SAMPLE_RATE).samples)
    timestamps = get_speech_timestamps(
        samples,
        _load_model(),
        sampling_rate=VAD_SAMPLE_RATE,
        threshold=config.threshold,
        min_silence_duration_ms=config.min_silence_ms,
        speech_pad_ms=config.speech_pad_ms,
    )
    return [Segment(t["start"] / VAD_SAMPLE_RATE, t["end"] / VAD_SAMPLE_RATE) for t in timestamps]


def collapse_pauses(audio: Audio, segments: list[Segment], max_pause_s: float) -> Audio:
    if not segments:
        return audio
    rate = audio.sample_rate
    pieces = []
    for index, segment in enumerate(segments):
        start, end = round(segment.start_s * rate), round(segment.end_s * rate)
        if index:
            previous_end = round(segments[index - 1].end_s * rate)
            pause = min(start - previous_end, round(max_pause_s * rate))
            pieces.append(_shorten(audio.samples[previous_end:start], pause))
        pieces.append(audio.samples[start:end])
    return Audio(np.concatenate(pieces), rate)


def _shorten(gap: np.ndarray, size: int) -> np.ndarray:
    if len(gap) <= size:
        return gap
    half = size // 2
    left, right = gap[:half].copy(), gap[len(gap) - (size - half) :].copy()
    fade = min(half, size - half) // 2
    if fade:
        ramp = np.linspace(1, 0, fade, dtype=np.float32)
        left[-fade:] *= ramp
        right[:fade] *= ramp[::-1]
    return np.concatenate([left, right])
