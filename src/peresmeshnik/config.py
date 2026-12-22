from __future__ import annotations

import os
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("PERESMESHNIK_CONFIG", ROOT / "configs" / "default.yaml"))
WEIGHTS_DIR = ROOT / "weights"
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = ROOT / "reports"


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    target_lufs: float
    peak_limit: float
    min_speech_s: float
    max_reference_s: float


@dataclass(frozen=True)
class VadConfig:
    threshold: float
    min_silence_ms: int
    speech_pad_ms: int
    max_pause_ms: int


@dataclass(frozen=True)
class DenoiseConfig:
    model: str
    stem: str
    shifts: int


@dataclass(frozen=True)
class TtsConfig:
    default_engine: str
    max_text_chars: int
    seed: int
    xtts: dict[str, Any]
    qwen3: dict[str, Any]


@dataclass(frozen=True)
class EvaluationConfig:
    speaker_model: str
    asr_model: str
    asr_compute_type: str
    similarity_threshold: float
    wer_threshold: float


@dataclass(frozen=True)
class ExperimentConfig:
    durations_s: list[int]
    snrs_db: list[int | None]
    denoise: list[bool]
    engines: list[str]
    speakers_per_language: int


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    vad: VadConfig
    denoise: DenoiseConfig
    tts: TtsConfig
    evaluation: EvaluationConfig
    experiment: ExperimentConfig


SECTIONS = {
    "audio": AudioConfig,
    "vad": VadConfig,
    "denoise": DenoiseConfig,
    "tts": TtsConfig,
    "evaluation": EvaluationConfig,
    "experiment": ExperimentConfig,
}


def parse_config(raw: dict[str, Any]) -> Config:
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Неизвестные секции конфигурации: {sorted(unknown)}")
    return Config(**{name: cls(**raw[name]) for name, cls in SECTIONS.items()})


@lru_cache(maxsize=1)
def get_config() -> Config:
    return parse_config(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")))
