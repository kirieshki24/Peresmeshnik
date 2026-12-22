from __future__ import annotations

from typing import Any

import numpy as np
import torch

from peresmeshnik.errors import EngineUnavailableError
from peresmeshnik.tts.base import TtsEngine, VoiceReference

LANGUAGE_NAMES = {"ru": "Russian", "en": "English"}


class Qwen3Engine(TtsEngine):
    name = "qwen3"
    title = "Qwen3-TTS 1.7B"
    needs_reference_text = True

    def __init__(self, options: dict[str, Any], device: str | None = None) -> None:
        super().__init__(device)
        self._options = options

    def load(self) -> None:
        if self.is_loaded:
            return
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as error:
            raise EngineUnavailableError("Пакет qwen-tts не установлен") from error
        dtype = getattr(torch, self._options["dtype"]) if self.device.startswith("cuda") else torch.float32
        self._model = Qwen3TTSModel.from_pretrained(
            self._options["repo"], device_map=self.device, dtype=dtype, attn_implementation="sdpa"
        )

    def _generate(self, text: str, language: str, reference: VoiceReference) -> tuple[np.ndarray, int]:
        wavs, sample_rate = self._model.generate_voice_clone(
            text=text,
            language=LANGUAGE_NAMES[language],
            ref_audio=(reference.audio.samples, reference.audio.sample_rate),
            ref_text=reference.text,
            x_vector_only_mode=not reference.text,
            max_new_tokens=self._options["max_new_tokens"],
        )
        return wavs[0], sample_rate
