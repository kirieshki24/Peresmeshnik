import numpy as np
import pytest

from peresmeshnik.audio import Audio
from peresmeshnik.dataset.build import cut_at_pause
from peresmeshnik.preprocessing.vad import Segment, collapse_pauses


def test_long_pauses_are_shortened(tone):
    silence = np.zeros(48000, dtype=np.float32)
    audio = Audio(np.concatenate([silence, tone.samples, silence, tone.samples]), 24000)
    result = collapse_pauses(audio, [Segment(2, 6), Segment(8, 12)], 0.2)
    assert result.duration_s == pytest.approx(8.2, abs=0.01)


def test_short_pauses_are_kept(tone):
    audio = Audio(np.concatenate([tone.samples, np.zeros(2400, dtype=np.float32), tone.samples]), 24000)
    result = collapse_pauses(audio, [Segment(0, 4), Segment(4.1, 8.1)], 0.2)
    np.testing.assert_array_equal(result.samples, audio.samples)


def test_audio_without_speech_is_returned_as_is(tone):
    assert collapse_pauses(tone, [], 0.2) is tone


def test_cut_prefers_pause():
    samples = np.ones(24000 * 4, dtype=np.float32)
    pause = slice(round(2.7 * 24000), round(2.8 * 24000))
    samples[pause] = 0
    assert 2.7 <= cut_at_pause(Audio(samples, 24000), 3.0).duration_s <= 2.8
