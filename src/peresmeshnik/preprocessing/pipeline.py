from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from peresmeshnik.audio import Audio, normalize_loudness
from peresmeshnik.config import Config
from peresmeshnik.errors import InvalidAudioError
from peresmeshnik.preprocessing.denoise import DemucsDenoiser
from peresmeshnik.preprocessing.vad import Segment, collapse_pauses, detect_speech


@dataclass(frozen=True)
class PreprocessingReport:
    input_duration_s: float
    output_duration_s: float
    speech_duration_s: float
    denoised: bool
    denoise_time_s: float
    vad_time_s: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PreprocessedReference:
    audio: Audio
    segments: list[Segment]
    report: PreprocessingReport


class ReferencePreprocessor:
    def __init__(self, config: Config, device: str | None = None) -> None:
        self._config = config
        self._denoiser = DemucsDenoiser(config.denoise, device)

    def __call__(self, audio: Audio, denoise: bool = True, strict: bool = True) -> PreprocessedReference:
        settings = self._config.audio
        source_duration = audio.duration_s

        started = time.perf_counter()
        if denoise:
            audio = self._denoiser(audio)
        denoise_time = time.perf_counter() - started

        started = time.perf_counter()
        segments = detect_speech(audio, self._config.vad)
        vad_time = time.perf_counter() - started
        speech_duration = sum(s.duration_s for s in segments)
        if strict and speech_duration < settings.min_speech_s * 0.8:
            raise InvalidAudioError(
                f"В образце найдено {speech_duration:.1f} с речи, нужно не меньше {settings.min_speech_s:.0f} с"
            )

        trimmed = collapse_pauses(audio, segments, self._config.vad.max_pause_ms / 1000)
        trimmed = trimmed.head(settings.max_reference_s).resampled(settings.sample_rate)
        result = normalize_loudness(trimmed, settings.target_lufs, settings.peak_limit)
        report = PreprocessingReport(
            input_duration_s=round(source_duration, 3),
            output_duration_s=round(result.duration_s, 3),
            speech_duration_s=round(speech_duration, 3),
            denoised=denoise,
            denoise_time_s=round(denoise_time, 3),
            vad_time_s=round(vad_time, 3),
        )
        return PreprocessedReference(result, segments, report)
