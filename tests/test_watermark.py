import numpy as np
import soundfile as sf

from peresmeshnik.audio import Audio, si_sdr
from peresmeshnik.watermark import NOTICE, detect_watermark, embed_watermark, save_marked_wav


def test_watermark_is_detected_after_gain_and_pcm(noise, tmp_path):
    marked = embed_watermark(noise)
    path = save_marked_wav(tmp_path / "marked.wav", Audio(marked.samples * 0.4, 24000), "test")
    samples, rate = sf.read(path, dtype="float32")
    assert detect_watermark(Audio(samples, rate)).detected


def test_clean_audio_is_not_flagged(noise):
    assert not detect_watermark(noise).detected


def test_watermark_is_quiet(noise):
    assert si_sdr(embed_watermark(noise).samples, noise.samples) > 15


def test_metadata_marks_synthetic_speech(noise, tmp_path):
    path = save_marked_wav(tmp_path / "marked.wav", noise, "test")
    with sf.SoundFile(path) as file:
        assert file.comment == NOTICE


def test_duration_is_preserved():
    audio = Audio(np.random.default_rng(3).normal(0, 0.1, 24123).astype(np.float32), 24000)
    assert len(embed_watermark(audio).samples) == 24123
