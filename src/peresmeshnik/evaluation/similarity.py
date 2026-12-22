from __future__ import annotations

import numpy as np
import torch

from peresmeshnik.audio import Audio
from peresmeshnik.config import WEIGHTS_DIR

ECAPA_SAMPLE_RATE = 16000


class SpeakerEncoder:
    def __init__(self, source: str, device: str | None = None) -> None:
        self._source = source
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _load(self):
        if self._model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            self._model = EncoderClassifier.from_hparams(
                source=self._source,
                savedir=str(WEIGHTS_DIR / "ecapa"),
                run_opts={"device": self._device},
                local_strategy=LocalStrategy.COPY,
            )
        return self._model

    @torch.inference_mode()
    def embed(self, audio: Audio) -> np.ndarray:
        samples = torch.from_numpy(audio.resampled(ECAPA_SAMPLE_RATE).samples).unsqueeze(0)
        return self._load().encode_batch(samples).squeeze().cpu().numpy()

    def similarity(self, first: Audio, second: Audio) -> float:
        return cosine(self.embed(first), self.embed(second))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
