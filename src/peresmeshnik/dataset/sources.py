from __future__ import annotations

import csv
import io
import shutil
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from peresmeshnik.audio import Audio, load_audio

COMMON_VOICE = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main"
DEMAND = "https://zenodo.org/records/1227121/files"
DOWNLOADS = {
    "cv_ru_dev.tsv": f"{COMMON_VOICE}/transcript/ru/dev.tsv",
    "cv_ru_dev.tar": f"{COMMON_VOICE}/audio/ru/dev/ru_dev_0.tar",
    "librispeech_test_clean.tar.gz": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "demand_cafeteria.zip": f"{DEMAND}/PCAFETER_48k.zip",
    "demand_traffic.zip": f"{DEMAND}/STRAFFIC_48k.zip",
    "vibe_ace.ogg": "https://raw.githubusercontent.com/librosa/data/main/audio/Kevin_MacLeod_-_Vibe_Ace.ogg",
}
MUSIC_FILE = "vibe_ace.ogg"
NOISE_ARCHIVES = {"cafe": "demand_cafeteria.zip", "street": "demand_traffic.zip"}

CLIPS_PER_SPEAKER = 14


@dataclass
class Speaker:
    source_id: str
    language: str
    gender: str
    corpus: str
    clips: list[tuple[str, Audio]] = field(default_factory=list)


def download_all(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        target = directory / name
        if target.exists():
            continue
        partial = target.with_name(target.name + ".part")
        print(f"Загрузка {url}", flush=True)
        with urllib.request.urlopen(url) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)
        partial.replace(target)


def read_common_voice(directory: Path, max_speakers_per_gender: int = 60) -> list[Speaker]:
    genders = {"male_masculine": "m", "female_feminine": "f"}
    rows_by_client: dict[str, list[dict]] = defaultdict(list)
    with (directory / "cv_ru_dev.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["gender"] in genders and int(row["down_votes"]) == 0:
                rows_by_client[row["client_id"]].append(row)

    speakers: dict[str, Speaker] = {}
    wanted: dict[str, str] = {}
    counts = {"m": 0, "f": 0}
    for client in sorted(rows_by_client):
        rows = sorted(rows_by_client[client], key=lambda r: r["path"])[:CLIPS_PER_SPEAKER]
        gender = genders[rows[0]["gender"]]
        if len(rows) < 8 or counts[gender] >= max_speakers_per_gender:
            continue
        counts[gender] += 1
        speakers[client] = Speaker(client[:16], "ru", gender, "Common Voice 22.0")
        wanted.update({row["path"]: client for row in rows})

    with tarfile.open(directory / "cv_ru_dev.tar") as archive:
        for member in archive:
            name = Path(member.name).name
            if name in wanted:
                clip = load_audio(io.BytesIO(archive.extractfile(member).read()))
                speakers[wanted[name]].clips.append((name, clip))
    return list(speakers.values())


def read_librispeech(directory: Path) -> list[Speaker]:
    genders: dict[str, str] = {}
    speakers: dict[str, Speaker] = {}
    with tarfile.open(directory / "librispeech_test_clean.tar.gz") as archive:
        for member in archive:
            path = Path(member.name)
            if path.name == "SPEAKERS.TXT":
                for line in archive.extractfile(member).read().decode("utf-8").splitlines():
                    if not line.startswith(";"):
                        speaker_id, gender = (part.strip() for part in line.split("|")[:2])
                        genders[speaker_id] = gender.lower()
            elif path.suffix == ".flac":
                speaker_id = path.name.split("-")[0]
                speaker = speakers.setdefault(speaker_id, Speaker(speaker_id, "en", "", "LibriSpeech test-clean"))
                if len(speaker.clips) < CLIPS_PER_SPEAKER:
                    speaker.clips.append((path.name, load_audio(io.BytesIO(archive.extractfile(member).read()))))
    for speaker in speakers.values():
        speaker.gender = genders[speaker.source_id]
        speaker.clips.sort(key=lambda clip: clip[0])
    return [speakers[key] for key in sorted(speakers, key=int)]


def read_noises(directory: Path) -> dict[str, Audio]:
    noises = {}
    for name, archive_name in NOISE_ARCHIVES.items():
        with zipfile.ZipFile(directory / archive_name) as archive:
            channel = next(n for n in archive.namelist() if n.endswith("ch01.wav"))
            noises[name] = load_audio(io.BytesIO(archive.read(channel)))
    noises["music"] = load_audio(directory / MUSIC_FILE)
    return noises
