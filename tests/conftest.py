import numpy as np
import pytest

from peresmeshnik.audio import Audio


def harmonic_tone(frequency: float, seconds: float, sample_rate: int = 24000) -> np.ndarray:
    time = np.arange(round(seconds * sample_rate)) / sample_rate
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 3 * time)
    wave = sum(np.sin(2 * np.pi * frequency * k * time) / k for k in range(1, 30) if frequency * k < 11000)
    return (0.2 * envelope * wave).astype(np.float32)


@pytest.fixture
def tone() -> Audio:
    return Audio(harmonic_tone(150, 4.0), 24000)


@pytest.fixture
def noise() -> Audio:
    return Audio(np.random.default_rng(0).normal(0, 0.1, 24000 * 5).astype(np.float32), 24000)
