from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from peresmeshnik.audio import Audio
from peresmeshnik.config import Config, get_config
from peresmeshnik.errors import InvalidTextError
from peresmeshnik.evaluation.acoustics import f0_contour, f0_shift_semitones
from peresmeshnik.evaluation.intelligibility import Transcriber, char_error_rate, word_error_rate
from peresmeshnik.evaluation.similarity import SpeakerEncoder
from peresmeshnik.preprocessing.pipeline import PreprocessedReference, ReferencePreprocessor
from peresmeshnik.tts.base import LANGUAGES, Synthesis, TtsEngine, VoiceReference
from peresmeshnik.tts.registry import create_engine
from peresmeshnik.watermark import detect_watermark, embed_watermark, save_marked_wav


@dataclass(frozen=True)
class QualityReport:
    speaker_similarity: float
    wer: float
    cer: float
    rtf: float
    generation_time_s: float
    duration_s: float
    transcript: str
    f0_reference_hz: float
    f0_synthesized_hz: float
    f0_shift_semitones: float


@dataclass(frozen=True)
class CloningResult:
    audio: Audio
    reference: PreprocessedReference
    reference_text: str | None
    text: str
    language: str
    engine: str
    seed: int
    quality: QualityReport
    watermark_score: float

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "synthetic": True,
            "engine": self.engine,
            "language": self.language,
            "text": self.text,
            "seed": self.seed,
            "reference_text": self.reference_text,
            "preprocessing": self.reference.report.to_dict(),
            "quality": asdict(self.quality),
            "watermark_score": self.watermark_score,
        }

    def save(self, directory: str | Path, stem: str) -> tuple[Path, Path]:
        directory = Path(directory)
        wav = save_marked_wav(directory / f"{stem}.wav", self.audio, self.engine)
        report = directory / f"{stem}.json"
        report.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return wav, report


def validate_text(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if not any(c.isalnum() for c in text):
        raise InvalidTextError("Введите текст для озвучивания")
    if len(text) > max_chars:
        raise InvalidTextError(f"Текст длиннее {max_chars} символов: {len(text)}")
    return text


class VoiceCloner:
    def __init__(self, config: Config | None = None, device: str | None = None) -> None:
        self.config = config or get_config()
        self.device = device
        self.preprocessor = ReferencePreprocessor(self.config, device)
        self.encoder = SpeakerEncoder(self.config.evaluation.speaker_model, device)
        self.transcriber = Transcriber(
            self.config.evaluation.asr_model, self.config.evaluation.asr_compute_type, device
        )
        self._engines: dict[str, TtsEngine] = {}

    def engine(self, name: str) -> TtsEngine:
        if name not in self._engines:
            self._engines[name] = create_engine(name, self.config.tts, self.device)
        return self._engines[name]

    def clone(
        self,
        reference: Audio,
        text: str,
        language: str,
        engine: str | None = None,
        denoise: bool = True,
        reference_text: str | None = None,
        reference_language: str | None = None,
        seed: int | None = None,
    ) -> CloningResult:
        if language not in LANGUAGES:
            raise InvalidTextError(f"Язык {language!r} не поддерживается, доступны: {', '.join(LANGUAGES)}")
        text = validate_text(text, self.config.tts.max_text_chars)
        tts = self.engine(engine or self.config.tts.default_engine)
        seed = self.config.tts.seed if seed is None else seed

        prepared = self.preprocessor(reference, denoise=denoise)
        if tts.needs_reference_text and not reference_text:
            reference_text = self.transcriber.transcribe(prepared.audio, reference_language or language)
        synthesis = tts.synthesize(text, language, VoiceReference(prepared.audio, reference_text), seed)
        marked = embed_watermark(synthesis.audio)
        return CloningResult(
            audio=marked,
            reference=prepared,
            reference_text=reference_text,
            text=text,
            language=language,
            engine=tts.name,
            seed=seed,
            quality=self._evaluate(prepared.audio, synthesis, marked, text, language),
            watermark_score=detect_watermark(marked).score,
        )

    def _evaluate(
        self, reference: Audio, synthesis: Synthesis, output: Audio, text: str, language: str
    ) -> QualityReport:
        transcript = self.transcriber.transcribe(output, language)
        reference_f0, output_f0 = f0_contour(reference), f0_contour(output)
        return QualityReport(
            speaker_similarity=round(self.encoder.similarity(reference, output), 4),
            wer=round(word_error_rate(text, transcript, language), 4),
            cer=round(char_error_rate(text, transcript, language), 4),
            rtf=round(synthesis.rtf, 3),
            generation_time_s=round(synthesis.generation_time_s, 3),
            duration_s=round(output.duration_s, 3),
            transcript=transcript,
            f0_reference_hz=round(reference_f0.median_hz, 1),
            f0_synthesized_hz=round(output_f0.median_hz, 1),
            f0_shift_semitones=round(f0_shift_semitones(reference_f0, output_f0), 2),
        )
