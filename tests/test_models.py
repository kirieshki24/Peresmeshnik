import numpy as np
import pytest
import torch

from peresmeshnik.audio import load_audio
from peresmeshnik.config import ROOT, get_config
from peresmeshnik.tts.base import VoiceReference
from peresmeshnik.tts.fast_predictor import sample_token
from peresmeshnik.tts.registry import create_engine

SAMPLE = ROOT / "app" / "examples" / "Русский, женский голос.wav"


def test_sampling_respects_top_k():
    logits = torch.tensor([[5.0, 4.0, -1.0, -2.0]]).repeat(200, 1)
    assert set(sample_token(logits, 1.0, 2, 1.0).flatten().tolist()) <= {0, 1}


def test_sampling_respects_top_p():
    logits = torch.tensor([[10.0, 1.0, 0.0]]).repeat(200, 1)
    assert set(sample_token(logits, 1.0, 0, 0.9).flatten().tolist()) == {0}


@pytest.mark.models
@pytest.mark.skipif(not torch.cuda.is_available(), reason="нужна видеокарта")
def test_fast_predictor_matches_library_output():
    engine = create_engine("qwen3", get_config().tts)
    engine.load()
    reference = VoiceReference(load_audio(SAMPLE).head(4))
    fast = engine.synthesize("Проверка синтеза.", "ru", reference, seed=1).audio.samples
    del engine._model.model.talker.code_predictor.generate
    original = engine.synthesize("Проверка синтеза.", "ru", reference, seed=1).audio.samples
    np.testing.assert_array_equal(fast, original)
