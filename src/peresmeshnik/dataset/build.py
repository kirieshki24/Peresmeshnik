from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from peresmeshnik.audio import Audio, mix_at_snr, normalize_loudness, rms, save_wav
from peresmeshnik.config import DATA_DIR, Config, get_config
from peresmeshnik.dataset.sources import Speaker, download_all, read_common_voice, read_librispeech, read_noises
from peresmeshnik.evaluation.similarity import SpeakerEncoder, cosine
from peresmeshnik.preprocessing.vad import collapse_pauses, detect_speech

RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = DATA_DIR / "dataset"
ANCHOR_DURATION_S = 10.0
CUT_WINDOW_S = 0.5
FRAME_S = 0.02
SEED = 42
# Больше 70 дБ у бытового микрофона не бывает: паузы вырезаны шумоподавлением браузера
MAX_PLAUSIBLE_SNR_DB = 70.0
# В Common Voice один человек может записываться под разными идентификаторами
MAX_CROSS_SPEAKER_SIMILARITY = 0.5


@dataclass(frozen=True)
class SpeakerMaterial:
    speaker: Speaker
    snr_db: float
    reference: Audio
    anchor: Audio
    reference_clips: list[str]
    anchor_clips: list[str]


def estimate_snr_db(audio: Audio, segments: list) -> float:
    mask = np.zeros(len(audio.samples), dtype=bool)
    for segment in segments:
        mask[round(segment.start_s * audio.sample_rate) : round(segment.end_s * audio.sample_rate)] = True
    if mask.sum() < audio.sample_rate or (~mask).sum() < 0.2 * audio.sample_rate:
        return float("nan")
    noise = rms(audio.samples[~mask])
    speech = max(rms(audio.samples[mask]) ** 2 - noise**2, 1e-12)
    return float(10 * np.log10(speech / noise**2))


def cut_at_pause(audio: Audio, duration_s: float) -> Audio:
    frame = round(FRAME_S * audio.sample_rate)
    end = min(round(duration_s * audio.sample_rate), len(audio.samples))
    start = max(end - round(CUT_WINDOW_S * audio.sample_rate), 0)
    frames = range(start, end - frame + 1, frame)
    quietest = min(frames, key=lambda i: rms(audio.samples[i : i + frame]))
    return Audio(audio.samples[: quietest + frame], audio.sample_rate)


def concatenate(clips: list[tuple[str, Audio]], required_s: float) -> tuple[Audio, list[str], int] | None:
    pieces, names, total = [], [], 0.0
    for used, (name, clip) in enumerate(clips, start=1):
        pieces.append(clip.samples)
        names.append(name)
        total += clip.duration_s
        if total >= required_s:
            return Audio(np.concatenate(pieces), clip.sample_rate), names, used
    return None


def prepare_speaker(speaker: Speaker, config: Config) -> SpeakerMaterial | None:
    clean_clips, snrs = [], []
    for name, clip in speaker.clips:
        segments = detect_speech(clip, config.vad)
        if not segments:
            continue
        snrs.append(estimate_snr_db(clip, segments))
        speech = collapse_pauses(clip, segments, config.vad.max_pause_ms / 1000).resampled(config.audio.sample_rate)
        clean_clips.append((name, normalize_loudness(speech, config.audio.target_lufs, config.audio.peak_limit)))

    reference = concatenate(clean_clips, max(config.experiment.durations_s))
    if reference is None or np.isnan(snrs).all():
        return None
    audio, names, used = reference
    anchor = concatenate(clean_clips[used:], ANCHOR_DURATION_S)
    if anchor is None:
        return None
    return SpeakerMaterial(speaker, float(np.nanmedian(snrs)), audio, anchor[0], names, anchor[1])


def select_speakers(speakers: list[Speaker], config: Config, encoder: SpeakerEncoder) -> list[SpeakerMaterial]:
    prepared = (prepare_speaker(speaker, config) for speaker in speakers)
    materials = [m for m in prepared if m and m.snr_db <= MAX_PLAUSIBLE_SNR_DB]
    per_gender = config.experiment.speakers_per_language // 2
    selected = []
    for gender in ("f", "m"):
        embeddings: list[np.ndarray] = []
        for material in sorted(materials, key=lambda m: -m.snr_db):
            if material.speaker.gender != gender or len(embeddings) == per_gender:
                continue
            embedding = encoder.embed(material.reference)
            if all(cosine(embedding, other) <= MAX_CROSS_SPEAKER_SIMILARITY for other in embeddings):
                embeddings.append(embedding)
                selected.append(material)
        if len(embeddings) < per_gender:
            raise RuntimeError(f"Недостаточно дикторов: {gender}, найдено {len(embeddings)}")
    return selected


def write_references(
    material: SpeakerMaterial, speaker_id: str, noise_name: str, noise: Audio, offset_s: float, config: Config
) -> list[dict]:
    rows = []
    start = round(offset_s * noise.sample_rate)
    segment = Audio(noise.samples[start:], noise.sample_rate).resampled(config.audio.sample_rate)
    for duration in config.experiment.durations_s:
        clean = cut_at_pause(material.reference, duration)
        for snr in config.experiment.snrs_db:
            audio = clean if snr is None else mix_at_snr(clean, segment, snr)
            label = "clean" if snr is None else f"snr{snr}"
            path = save_wav(DATASET_DIR / speaker_id / f"ref_{duration:02d}s_{label}.wav", audio)
            rows.append(
                {
                    "speaker": speaker_id,
                    "language": material.speaker.language,
                    "gender": material.speaker.gender,
                    "duration_s": duration,
                    "snr_db": snr,
                    "noise": None if snr is None else noise_name,
                    "actual_duration_s": round(audio.duration_s, 3),
                    "path": path.relative_to(DATASET_DIR).as_posix(),
                }
            )
    return rows


def build(config: Config) -> None:
    download_all(RAW_DIR)
    encoder = SpeakerEncoder(config.evaluation.speaker_model)
    noises = read_noises(RAW_DIR)
    noise_names = list(noises)
    rng = np.random.default_rng(SEED)
    references, cards = [], []
    for language, reader in (("ru", read_common_voice), ("en", read_librispeech)):
        selected = select_speakers(reader(RAW_DIR), config, encoder)
        for index, material in enumerate(selected):
            speaker = material.speaker
            speaker_id = f"{language}_{speaker.gender}{index % (len(selected) // 2) + 1:02d}"
            noise_name = noise_names[index % len(noise_names)]
            noise = noises[noise_name]
            offset = float(rng.uniform(0, noise.duration_s - max(config.experiment.durations_s) - 1))
            references.extend(write_references(material, speaker_id, noise_name, noise, offset, config))
            save_wav(DATASET_DIR / speaker_id / "anchor.wav", material.anchor)
            cards.append(
                {
                    "speaker": speaker_id,
                    "language": language,
                    "gender": speaker.gender,
                    "corpus": speaker.corpus,
                    "source_id": speaker.source_id,
                    "recording_snr_db": round(material.snr_db, 1),
                    "noise": noise_name,
                    "noise_offset_s": round(offset, 2),
                    "anchor_duration_s": round(material.anchor.duration_s, 2),
                    "reference_clips": ";".join(material.reference_clips),
                    "anchor_clips": ";".join(material.anchor_clips),
                }
            )
    pd.DataFrame(references).to_csv(DATASET_DIR / "references.csv", index=False)
    pd.DataFrame(cards).to_csv(DATASET_DIR / "speakers.csv", index=False)
    print(f"Дикторов: {len(cards)}, образцов: {len(references)}")


def main() -> None:
    argparse.ArgumentParser(description="Сборка контрольного датасета").parse_args()
    build(get_config())


if __name__ == "__main__":
    main()
