from __future__ import annotations

import numpy as np
import torch

from peresmeshnik.audio import EPS, Audio
from peresmeshnik.config import DenoiseConfig


class DemucsDenoiser:
    def __init__(self, config: DenoiseConfig, device: str | None = None) -> None:
        self._config = config
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _load(self):
        if self._model is None:
            from demucs.pretrained import get_model

            self._model = get_model(self._config.model).to(self._device).eval()
        return self._model

    @torch.inference_mode()
    def __call__(self, audio: Audio) -> Audio:
        from demucs.apply import apply_model

        model = self._load()
        source = audio.resampled(model.samplerate).samples
        mean, std = float(source.mean()), float(source.std()) + EPS
        mixture = torch.from_numpy((source - mean) / std).expand(1, model.audio_channels, -1)
        stems = apply_model(model, mixture, device=self._device, shifts=self._config.shifts, split=True, overlap=0.25)
        vocals = stems[0, model.sources.index(self._config.stem)].mean(dim=0).cpu().numpy()
        cleaned = Audio((vocals * std + mean).astype(np.float32), model.samplerate)
        return cleaned.resampled(audio.sample_rate)
