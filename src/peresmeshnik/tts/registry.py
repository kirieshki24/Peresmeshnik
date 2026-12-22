from __future__ import annotations

from peresmeshnik.config import TtsConfig
from peresmeshnik.tts.base import TtsEngine
from peresmeshnik.tts.qwen3 import Qwen3Engine
from peresmeshnik.tts.xtts import XttsEngine

ENGINES: dict[str, type[TtsEngine]] = {XttsEngine.name: XttsEngine, Qwen3Engine.name: Qwen3Engine}


def create_engine(name: str, config: TtsConfig, device: str | None = None) -> TtsEngine:
    if name not in ENGINES:
        raise KeyError(f"Неизвестная модель {name!r}, доступны: {', '.join(ENGINES)}")
    return ENGINES[name](getattr(config, name), device)
