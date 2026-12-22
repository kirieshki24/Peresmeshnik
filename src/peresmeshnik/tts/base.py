from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

from peresmeshnik.audio import Audio

LANGUAGES = {"ru": "Русский", "en": "English"}


@dataclass(frozen=True)
class VoiceReference:
    audio: Audio
    text: str | None = None


@dataclass(frozen=True)
class Synthesis:
    audio: Audio
    generation_time_s: float

    @property
    def rtf(self) -> float:
        return self.generation_time_s / max(self.audio.duration_s, 1e-6)


class TtsEngine(ABC):
    name: str
    title: str
    needs_reference_text = False

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def _generate(self, text: str, language: str, reference: VoiceReference) -> tuple[np.ndarray, int]: ...

    def unload(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def synthesize(self, text: str, language: str, reference: VoiceReference, seed: int | None = None) -> Synthesis:
        self.load()
        if seed is not None:
            torch.manual_seed(seed)
        self._synchronize()
        started = time.perf_counter()
        samples, sample_rate = self._generate(text, language, reference)
        self._synchronize()
        elapsed = time.perf_counter() - started
        return Synthesis(Audio(np.asarray(samples, dtype=np.float32), sample_rate), elapsed)

    def _synchronize(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
