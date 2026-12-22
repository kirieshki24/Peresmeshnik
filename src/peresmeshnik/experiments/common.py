from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import yaml

from peresmeshnik.audio import Audio, load_audio
from peresmeshnik.config import OUTPUTS_DIR, REPORTS_DIR, ROOT
from peresmeshnik.dataset.build import DATASET_DIR

RUN_DIR = OUTPUTS_DIR / "experiments"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"


def load_references() -> pd.DataFrame:
    frame = pd.read_csv(DATASET_DIR / "references.csv")
    frame["snr"] = [snr_label(value) for value in frame["snr_db"]]
    return frame


def snr_label(value: float | None) -> str:
    return "clean" if value is None or pd.isna(value) else str(int(value))


def condition_id(speaker: str, duration_s: int, snr: str, denoise: bool) -> str:
    return f"{speaker}_{duration_s:02d}s_{snr}_{'demucs' if denoise else 'raw'}"


def load_phrases() -> dict[str, list[str]]:
    return yaml.safe_load((ROOT / "configs" / "phrases.yaml").read_text(encoding="utf-8"))


def phrase_by_speaker(speakers: pd.DataFrame) -> dict[str, str]:
    phrases = load_phrases()
    assigned = {}
    for language, group in speakers.groupby("language"):
        for index, speaker in enumerate(sorted(group["speaker"])):
            assigned[speaker] = phrases[language][index % len(phrases[language])]
    return assigned


def load_anchor(speaker: str) -> Audio:
    return load_audio(DATASET_DIR / speaker / "anchor.wav")


def load_clean_reference(speaker: str, duration_s: int = 15) -> Audio:
    return load_audio(DATASET_DIR / speaker / f"ref_{duration_s:02d}s_clean.wav")


class JsonlStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.keys = {row["key"] for row in self}

    def __iter__(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)

    def append(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.keys.add(row["key"])

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self))
