from __future__ import annotations

import re
import unicodedata

import jiwer
import torch
from num2words import num2words

from peresmeshnik.audio import Audio

ASR_SAMPLE_RATE = 16000


def normalize_text(text: str, language: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е").replace("’", "'")
    text = re.sub(r"\d+", lambda m: f" {num2words(int(m.group()), lang=language)} ", text).replace("ё", "е")
    text = re.sub(r"(?<=\w)'(?=\w)", "", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def word_error_rate(reference: str, hypothesis: str, language: str) -> float:
    return float(jiwer.wer(normalize_text(reference, language), normalize_text(hypothesis, language)))


def char_error_rate(reference: str, hypothesis: str, language: str) -> float:
    return float(jiwer.cer(normalize_text(reference, language), normalize_text(hypothesis, language)))


class Transcriber:
    def __init__(self, model: str, compute_type: str, device: str | None = None) -> None:
        self._name = model
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._compute_type = compute_type if self._device == "cuda" else "int8"
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self._name, device=self._device, compute_type=self._compute_type)
        return self._model

    def transcribe(self, audio: Audio, language: str) -> str:
        samples = audio.resampled(ASR_SAMPLE_RATE).samples
        segments, _ = self._load().transcribe(
            samples, language=language, beam_size=5, temperature=0.0, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments)
