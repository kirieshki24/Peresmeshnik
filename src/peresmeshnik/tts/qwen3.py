from __future__ import annotations

from typing import Any

import numpy as np
import torch

from peresmeshnik.errors import EngineUnavailableError
from peresmeshnik.tts.base import TtsEngine, VoiceReference
from peresmeshnik.tts.fast_predictor import accelerate_code_predictor

LANGUAGE_NAMES = {"ru": "Russian", "en": "English"}
BASE_TOKENS = 60
TOKENS_PER_CHAR = 2.5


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
        if self._options["fast_predictor"]:
            accelerate_code_predictor(self._model.model.talker.code_predictor)

    def _generate(self, text: str, language: str, reference: VoiceReference) -> tuple[np.ndarray, int]:
        return self.generate_batch([text], language, [reference])[0]

    def generate_batch(
        self, texts: list[str], language: str, references: list[VoiceReference]
    ) -> list[tuple[np.ndarray, int]]:
        self.load()
        wavs, sample_rate = self._model.generate_voice_clone(
            text=texts,
            language=[LANGUAGE_NAMES[language]] * len(texts),
            ref_audio=[(reference.audio.samples, reference.audio.sample_rate) for reference in references],
            ref_text=[reference.text for reference in references],
            x_vector_only_mode=[not reference.text for reference in references],
            max_new_tokens=self._token_limit(texts),
        )
        return [(wav, sample_rate) for wav in wavs]

    # Один кадр длится 80 мс, запас примерно трёхкратный: модель иногда не ставит конец фразы
    def _token_limit(self, texts: list[str]) -> int:
        expected = BASE_TOKENS + TOKENS_PER_CHAR * max(map(len, texts))
        return min(round(expected), self._options["max_new_tokens"])
