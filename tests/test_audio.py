import io

import numpy as np
import pytest
import soundfile as sf

from peresmeshnik.audio import Audio, load_audio, mix_at_snr, normalize_loudness, rms, save_wav, si_sdr
from peresmeshnik.errors import InvalidAudioError


@pytest.mark.parametrize("snr_db", [20, 10, 0, -5])
def test_mix_has_requested_snr(tone, noise, snr_db):
    mixture = mix_at_snr(tone, noise, snr_db, peak_limit=100)
    residual = mixture.samples - tone.samples
    assert 20 * np.log10(rms(tone.samples) / rms(residual)) == pytest.approx(snr_db, abs=0.05)


def test_mix_repeats_short_noise(tone):
    noise = Audio(np.random.default_rng(1).normal(0, 0.1, 6000).astype(np.float32), 24000)
    assert len(mix_at_snr(tone, noise, 10).samples) == len(tone.samples)


def test_mix_never_clips(tone, noise):
    assert np.abs(mix_at_snr(tone, noise, -20).samples).max() <= 0.971


def test_loudness_reaches_target(tone):
    import pyloudnorm

    result = normalize_loudness(tone, -23, 0.97)
    measured = pyloudnorm.Meter(24000).integrated_loudness(result.samples.astype(np.float64))
    assert measured == pytest.approx(-23, abs=0.2)


def test_loudness_respects_peak_limit(tone):
    assert np.abs(normalize_loudness(tone, 0, 0.5).samples).max() <= 0.501


@pytest.mark.parametrize("fmt", ["WAV", "MP3", "OGG"])
def test_load_converts_stereo_to_mono(tone, fmt):
    buffer = io.BytesIO()
    sf.write(buffer, np.stack([tone.samples, tone.samples], axis=1), 24000, format=fmt)
    buffer.seek(0)
    audio = load_audio(buffer)
    assert audio.samples.ndim == 1
    assert audio.duration_s == pytest.approx(4.0, abs=0.1)


@pytest.mark.parametrize("payload", [b"", b"not audio at all"])
def test_load_rejects_garbage(payload):
    with pytest.raises(InvalidAudioError):
        load_audio(io.BytesIO(payload))


def test_load_rejects_silence(tmp_path):
    path = save_wav(tmp_path / "silence.wav", Audio(np.zeros(24000, dtype=np.float32), 24000))
    with pytest.raises(InvalidAudioError):
        load_audio(path)


def test_resample_preserves_duration(tone):
    assert tone.resampled(16000).duration_s == pytest.approx(tone.duration_s, abs=0.001)


def test_si_sdr_is_scale_invariant(tone, noise):
    noisy = mix_at_snr(tone, noise, 10).samples
    assert si_sdr(noisy, tone.samples) == pytest.approx(si_sdr(noisy * 3, tone.samples), abs=1e-3)
    assert si_sdr(noisy, tone.samples) == pytest.approx(10, abs=0.5)
