import numpy as np
import pytest
from conftest import harmonic_tone

from peresmeshnik.audio import Audio
from peresmeshnik.evaluation.acoustics import f0_contour, f0_shift_semitones, speech_to_background_db
from peresmeshnik.evaluation.intelligibility import normalize_text, word_error_rate
from peresmeshnik.evaluation.similarity import cosine


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Ещё раз, прошёл — дождь!", "ru", "еще раз прошел дождь"),
        ("Через 5 минут", "ru", "через пять минут"),
        ("Don't stop, it's 2 o'clock.", "en", "dont stop its two oclock"),
    ],
)
def test_normalization(text, language, expected):
    assert normalize_text(text, language) == expected


def test_wer_ignores_case_and_punctuation():
    assert word_error_rate("Привет, мир!", "привет мир", "ru") == 0


def test_wer_counts_substitutions():
    assert word_error_rate("one two three four", "one two tree four", "en") == pytest.approx(0.25)


def test_f0_of_known_tone():
    contour = f0_contour(Audio(harmonic_tone(200, 1.5), 24000))
    assert contour.median_hz == pytest.approx(200, rel=0.02)


def test_f0_shift_of_octave():
    low = f0_contour(Audio(harmonic_tone(110, 1.5), 24000))
    high = f0_contour(Audio(harmonic_tone(220, 1.5), 24000))
    assert f0_shift_semitones(low, high) == pytest.approx(12, abs=0.3)


def test_cosine():
    assert cosine(np.array([1.0, 0]), np.array([2.0, 0])) == pytest.approx(1)
    assert cosine(np.array([1.0, 0]), np.array([0, 3.0])) == pytest.approx(0)


def test_speech_to_background_level():
    rate = 24000
    noise = np.random.default_rng(0).normal(0, 1, rate).astype(np.float32)
    audio = Audio(np.concatenate([noise * 0.1, noise * 0.001]), rate)
    assert speech_to_background_db(audio) == pytest.approx(40, abs=1.5)
