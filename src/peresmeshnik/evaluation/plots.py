from __future__ import annotations

import librosa
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from peresmeshnik.audio import Audio
from peresmeshnik.evaluation.acoustics import (
    ANALYSIS_SAMPLE_RATE,
    HOP_LENGTH,
    N_MELS,
    f0_contour,
    mel_spectrogram_db,
)

F0_COLOR = "#ffffff"
FREQUENCY_TICKS_HZ = [128, 512, 1024, 2048, 4096, 8192]


def spectrogram_figure(tracks: dict[str, Audio], show_f0: bool = True, height: float = 2.3) -> Figure:
    figure, axes = plt.subplots(len(tracks), 1, figsize=(10, height * len(tracks)), squeeze=False, layout="constrained")
    image = None
    for axis, (title, audio) in zip(axes[:, 0], tracks.items(), strict=True):
        mel = mel_spectrogram_db(audio)
        duration = mel.shape[1] * HOP_LENGTH / ANALYSIS_SAMPLE_RATE
        image = axis.imshow(
            mel, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0, extent=(0, duration, 0, N_MELS)
        )
        if show_f0:
            contour = f0_contour(audio)
            axis.plot(contour.times_s, hz_to_mel_bin(contour.f0_hz), color=F0_COLOR, linewidth=2.0)
            title = f"{title} (медиана F0 = {contour.median_hz:.0f} Гц)"
        axis.set_yticks(hz_to_mel_bin(np.array(FREQUENCY_TICKS_HZ, dtype=float)), FREQUENCY_TICKS_HZ)
        axis.set_ylabel("Частота, Гц")
        axis.set_title(title, fontsize=11, loc="left")
    axes[-1, 0].set_xlabel("Время, с")
    figure.colorbar(image, ax=axes[:, 0], label="дБ", pad=0.01)
    return figure


def hz_to_mel_bin(frequency_hz: np.ndarray) -> np.ndarray:
    top = librosa.hz_to_mel(ANALYSIS_SAMPLE_RATE / 2)
    return librosa.hz_to_mel(frequency_hz) / top * N_MELS
