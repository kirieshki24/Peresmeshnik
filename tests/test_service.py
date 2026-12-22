import numpy as np
import pytest

from peresmeshnik.audio import Audio
from peresmeshnik.config import get_config, parse_config
from peresmeshnik.errors import InvalidAudioError, InvalidTextError
from peresmeshnik.preprocessing import pipeline
from peresmeshnik.preprocessing.pipeline import PreprocessedReference, PreprocessingReport, ReferencePreprocessor
from peresmeshnik.preprocessing.vad import Segment
from peresmeshnik.service import VoiceCloner, validate_text
from peresmeshnik.tts.base import TtsEngine


class FakeEngine(TtsEngine):
    name = "qwen3"
    title = "Fake"
    needs_reference_text = True

    def load(self):
        self._model = object()

    def _generate(self, text, language, reference):
        self.received = (text, language, reference)
        return np.random.default_rng(0).normal(0, 0.1, 48000).astype(np.float32), 24000


@pytest.fixture
def cloner(tone, monkeypatch):
    service = VoiceCloner(get_config(), device="cpu")
    report = PreprocessingReport(4, 4, 4, True, 0, 0)
    monkeypatch.setattr(
        service, "preprocessor", lambda audio, denoise: PreprocessedReference(audio, [Segment(0, 4)], report)
    )
    monkeypatch.setattr(service.transcriber, "transcribe", lambda audio, language: "привет мир")
    monkeypatch.setattr(service.encoder, "similarity", lambda a, b: 0.8)
    service._engines["qwen3"] = FakeEngine("cpu")
    return service


def test_clone_builds_full_report(cloner, tone, tmp_path):
    result = cloner.clone(tone, "Привет,  мир!", "ru")
    assert result.quality.wer == 0
    assert result.quality.speaker_similarity == 0.8
    assert result.reference_text == "привет мир"
    assert result.to_dict()["synthetic"] is True
    wav, report = result.save(tmp_path, "x")
    assert wav.exists() and report.exists()


def test_reference_text_is_not_recognized_twice(cloner, tone):
    assert cloner.clone(tone, "Привет", "ru", reference_text="Свой текст").reference_text == "Свой текст"


def test_unknown_language_is_rejected(cloner, tone):
    with pytest.raises(InvalidTextError):
        cloner.clone(tone, "Hallo", "de")


@pytest.mark.parametrize("text", ["", "  ", "...", "а" * 501])
def test_invalid_text_is_rejected(text):
    with pytest.raises(InvalidTextError):
        validate_text(text, 500)


def test_short_reference_is_rejected(tone, monkeypatch):
    monkeypatch.setattr(pipeline, "detect_speech", lambda audio, config: [Segment(0, 1)])
    with pytest.raises(InvalidAudioError):
        ReferencePreprocessor(get_config(), "cpu")(tone, denoise=False)


def test_long_reference_is_cut(monkeypatch):
    samples = np.random.default_rng(0).normal(0, 0.1, 24000 * 20).astype(np.float32)
    monkeypatch.setattr(pipeline, "detect_speech", lambda audio, config: [Segment(0, 20)])
    prepared = ReferencePreprocessor(get_config(), "cpu")(Audio(samples, 24000), denoise=False)
    assert prepared.audio.duration_s == pytest.approx(15)


def test_config_rejects_unknown_section():
    with pytest.raises(ValueError):
        parse_config({"unknown": {}})
