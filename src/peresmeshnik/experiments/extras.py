from __future__ import annotations

import argparse
import io
from itertools import combinations, product

import numpy as np
import pandas as pd
import soundfile as sf

from peresmeshnik.audio import Audio, load_audio, mix_at_snr
from peresmeshnik.config import DATA_DIR, get_config
from peresmeshnik.dataset.build import DATASET_DIR
from peresmeshnik.dataset.sources import read_noises
from peresmeshnik.evaluation.acoustics import speech_to_background_db
from peresmeshnik.evaluation.intelligibility import Transcriber, word_error_rate
from peresmeshnik.evaluation.similarity import SpeakerEncoder, cosine
from peresmeshnik.experiments.analyze import denoise_effect
from peresmeshnik.experiments.common import (
    RUN_DIR,
    TABLES_DIR,
    JsonlStore,
    load_anchor,
    load_clean_reference,
    phrase_by_speaker,
)
from peresmeshnik.preprocessing.denoise import DemucsDenoiser
from peresmeshnik.preprocessing.vad import detect_speech
from peresmeshnik.tts.base import VoiceReference
from peresmeshnik.tts.registry import create_engine
from peresmeshnik.watermark import detect_watermark, embed_watermark

FRAME_S = 0.01
CHUNK_S = 3.0
PAUSE_S = 1.0


def insert_pauses(audio: Audio) -> tuple[Audio, np.ndarray]:
    rate = audio.sample_rate
    pieces, labels = [], []
    for start in range(0, len(audio.samples), round(CHUNK_S * rate)):
        chunk = audio.samples[start : start + round(CHUNK_S * rate)]
        pause = np.zeros(round(PAUSE_S * rate), dtype=np.float32)
        pieces += [chunk, pause]
        labels += [np.ones(len(chunk), dtype=bool), np.zeros(len(pause), dtype=bool)]
    return Audio(np.concatenate(pieces), rate), np.concatenate(labels)


def evaluate_vad() -> pd.DataFrame:
    config = get_config()
    speakers = pd.read_csv(DATASET_DIR / "speakers.csv").set_index("speaker")
    noises = read_noises(DATA_DIR / "raw")
    denoiser = DemucsDenoiser(config.denoise)
    rows = []
    for speaker, card in speakers.iterrows():
        audio, truth = insert_pauses(load_clean_reference(speaker))
        noise = noises[card.noise]
        noise = Audio(noise.samples[round(card.noise_offset_s * noise.sample_rate) :], noise.sample_rate)
        for snr, denoise in product(config.experiment.snrs_db, config.experiment.denoise):
            signal = audio if snr is None else mix_at_snr(audio, noise, snr)
            signal = denoiser(signal) if denoise else signal
            predicted = np.zeros(len(truth), dtype=bool)
            for segment in detect_speech(signal, config.vad):
                start, end = (round(t * signal.sample_rate) for t in (segment.start_s, segment.end_s))
                predicted[start:end] = True
            step = round(FRAME_S * signal.sample_rate)
            actual, found = truth[::step], predicted[::step]
            rows.append(
                {
                    "speaker": speaker,
                    "snr": "clean" if snr is None else str(snr),
                    "denoise": denoise,
                    "speech_kept": found[actual].mean(),
                    "pause_removed": 1 - found[~actual].mean(),
                    "f1": 2 * (actual & found).sum() / (actual.sum() + found.sum()),
                }
            )
    return pd.DataFrame(rows).groupby(["snr", "denoise"], sort=False).mean(numeric_only=True).reset_index()


def similarity_bounds() -> pd.DataFrame:
    encoder = SpeakerEncoder(get_config().evaluation.speaker_model)
    speakers = pd.read_csv(DATASET_DIR / "speakers.csv")
    clean = {s: encoder.embed(load_clean_reference(s)) for s in speakers.speaker}
    anchor = {s: encoder.embed(load_anchor(s)) for s in speakers.speaker}
    language = speakers.set_index("speaker").language
    gender = speakers.set_index("speaker").gender
    rows = [("same_speaker", language[s], cosine(clean[s], anchor[s])) for s in clean]
    for a, b in combinations(clean, 2):
        if language[a] == language[b] and gender[a] == gender[b]:
            rows.append(("different_speakers", language[a], cosine(clean[a], clean[b])))
    frame = pd.DataFrame(rows, columns=["pair", "language", "similarity"])
    return frame.groupby(["pair", "language"])["similarity"].describe()[["count", "mean", "min", "max"]].reset_index()


def compare_prompt_modes() -> pd.DataFrame:
    config = get_config()
    prepared = JsonlStore(RUN_DIR / "prepared.jsonl").frame()
    phrases = phrase_by_speaker(prepared[["speaker", "language"]].drop_duplicates())
    selection = prepared[prepared.duration_s.eq(5) & prepared.snr.eq("clean") & ~prepared.denoise]
    engine = create_engine("qwen3", config.tts)
    encoder = SpeakerEncoder(config.evaluation.speaker_model)
    transcriber = Transcriber(config.evaluation.asr_model, config.evaluation.asr_compute_type)
    rows = []
    for row in selection.itertuples():
        clean = encoder.embed(load_clean_reference(row.speaker))
        for mode, text in (("icl", row.reference_text), ("xvector", None)):
            reference = VoiceReference(load_audio(RUN_DIR / row.path), text)
            result = engine.synthesize(phrases[row.speaker], row.language, reference, config.tts.seed)
            transcript = transcriber.transcribe(result.audio, row.language)
            rows.append(
                {
                    "mode": mode,
                    "language": row.language,
                    "similarity": cosine(clean, encoder.embed(result.audio)),
                    "wer": word_error_rate(phrases[row.speaker], transcript, row.language),
                    "rtf": result.rtf,
                }
            )
    return pd.DataFrame(rows).groupby("mode").mean(numeric_only=True).reset_index()


def through_mp3(audio: Audio) -> Audio:
    buffer = io.BytesIO()
    sf.write(buffer, audio.samples, audio.sample_rate, format="MP3")
    buffer.seek(0)
    return load_audio(buffer)


def evaluate_watermark() -> pd.DataFrame:
    config = get_config()
    encoder = SpeakerEncoder(config.evaluation.speaker_model)
    prepared = JsonlStore(RUN_DIR / "prepared.jsonl").frame()
    keys = prepared[prepared.duration_s.eq(10) & prepared.snr.eq("clean")].key
    rows = []
    for engine, key in product(("xtts", "qwen3"), keys):
        path = RUN_DIR / engine / f"{key}.wav"
        if not path.exists():
            continue
        plain = load_audio(path)
        marked = embed_watermark(plain)
        variants = {
            "без знака": plain,
            "со знаком": marked,
            "со знаком, MP3": through_mp3(marked),
            "со знаком, громкость −12 дБ": Audio(marked.samples * 0.25, marked.sample_rate),
        }
        original = encoder.embed(plain)
        for variant, audio in variants.items():
            verdict = detect_watermark(audio)
            rows.append((variant, verdict.detected, verdict.score, cosine(original, encoder.embed(audio))))
    frame = pd.DataFrame(rows, columns=["variant", "detected", "score", "similarity_to_unmarked"])
    return (
        frame.groupby("variant", sort=False)
        .agg(
            files=("detected", "size"),
            detected=("detected", "mean"),
            min_score=("score", "min"),
            median_score=("score", "median"),
            max_score=("score", "max"),
            similarity_to_unmarked=("similarity_to_unmarked", "mean"),
        )
        .reset_index()
    )


def evaluate_background() -> pd.DataFrame:
    prepared = JsonlStore(RUN_DIR / "prepared.jsonl").frame()
    stores = [JsonlStore(RUN_DIR / f"synthesis_{engine}.jsonl").frame() for engine in ("xtts", "qwen3")]
    synthesis = pd.concat([store for store in stores if not store.empty], ignore_index=True)
    synthesis["background_db"] = [speech_to_background_db(load_audio(RUN_DIR / path)) for path in synthesis.output]
    frame = synthesis.merge(prepared[["key", "speaker", "snr", "denoise"]], on="key")
    return denoise_effect(frame, "background_db")


STUDIES = {
    "vad": evaluate_vad,
    "bounds": similarity_bounds,
    "prompt_modes": compare_prompt_modes,
    "watermark": evaluate_watermark,
    "background": evaluate_background,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Дополнительные проверки модулей")
    parser.add_argument("study", choices=STUDIES)
    study = parser.parse_args().study
    table = STUDIES[study]()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES_DIR / f"{study}.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
