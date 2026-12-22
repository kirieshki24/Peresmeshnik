from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from peresmeshnik.audio import save_wav
from peresmeshnik.config import WEIGHTS_DIR
from peresmeshnik.errors import EngineUnavailableError
from peresmeshnik.tts.base import TtsEngine, VoiceReference

REQUIRED_FILES = ("config.json", "model.pth", "vocab.json", "speakers_xtts.pth")
OUTPUT_SAMPLE_RATE = 24000


class XttsEngine(TtsEngine):
    name = "xtts"
    title = "XTTS-v2"

    def __init__(self, options: dict[str, Any], device: str | None = None) -> None:
        super().__init__(device)
        self._options = options
        self._directory = WEIGHTS_DIR / "xtts-v2"

    def load(self) -> None:
        if self.is_loaded:
            return
        missing = [name for name in REQUIRED_FILES if not (self._directory / name).exists()]
        if missing:
            raise EngineUnavailableError(
                "Веса XTTS-v2 не найдены. Скачайте их командой `peresmeshnik download xtts --accept-cpml`"
            )
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        config = XttsConfig()
        config.load_json(str(self._directory / "config.json"))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=str(self._directory), eval=True, use_deepspeed=False)
        self._model = model.to(self.device)

    def download(self) -> Path:
        from huggingface_hub import snapshot_download

        snapshot_download(
            self._options["repo"],
            revision=self._options["revision"],
            local_dir=self._directory,
            allow_patterns=[*REQUIRED_FILES, "LICENSE.txt"],
        )
        return self._directory

    def _generate(self, text: str, language: str, reference: VoiceReference) -> tuple[np.ndarray, int]:
        config = self._model.config
        with tempfile.TemporaryDirectory() as directory:
            path = save_wav(Path(directory) / "reference.wav", reference.audio)
            gpt_latent, speaker_embedding = self._model.get_conditioning_latents(
                audio_path=[str(path)],
                gpt_cond_len=config.gpt_cond_len,
                gpt_cond_chunk_len=config.gpt_cond_chunk_len,
                max_ref_length=config.max_ref_len,
            )
        output = self._model.inference(
            text,
            language,
            gpt_latent,
            speaker_embedding,
            temperature=config.temperature,
            length_penalty=config.length_penalty,
            repetition_penalty=float(config.repetition_penalty),
            top_k=config.top_k,
            top_p=config.top_p,
            enable_text_splitting=True,
        )
        return output["wav"], OUTPUT_SAMPLE_RATE
