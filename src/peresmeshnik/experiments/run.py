from __future__ import annotations

import argparse
import time
from itertools import product

import torch

from peresmeshnik.audio import Audio, load_audio, save_wav, si_sdr
from peresmeshnik.config import get_config
from peresmeshnik.dataset.build import DATASET_DIR
from peresmeshnik.evaluation.acoustics import f0_contour, f0_shift_semitones
from peresmeshnik.evaluation.intelligibility import Transcriber, char_error_rate, word_error_rate
from peresmeshnik.evaluation.similarity import SpeakerEncoder, cosine
from peresmeshnik.experiments.common import (
    RUN_DIR,
    JsonlStore,
    condition_id,
    load_anchor,
    load_clean_reference,
    load_references,
    phrase_by_speaker,
)
from peresmeshnik.preprocessing.denoise import DemucsDenoiser
from peresmeshnik.preprocessing.pipeline import ReferencePreprocessor
from peresmeshnik.tts.base import VoiceReference
from peresmeshnik.tts.qwen3 import Qwen3Engine
from peresmeshnik.tts.registry import create_engine

PREPARED = RUN_DIR / "prepared.jsonl"
SPEED_TEXT = {
    "ru": "Синтез речи по короткому образцу позволяет озвучивать учебные материалы голосом диктора "
    "без студийной записи и без дополнительного обучения модели.",
    "en": "Zero-shot speech synthesis makes it possible to narrate study materials with the voice "
    "of a given speaker without studio recording or additional training.",
}
SPEED_REPEATS = 5
BATCH_SIZE = 8


def prepare() -> None:
    config = get_config()
    store = JsonlStore(PREPARED)
    preprocessor = ReferencePreprocessor(config)
    denoiser = DemucsDenoiser(config.denoise)
    encoder = SpeakerEncoder(config.evaluation.speaker_model)
    transcriber = Transcriber(config.evaluation.asr_model, config.evaluation.asr_compute_type)
    for speaker, group in load_references().groupby("speaker"):
        clean_embedding = encoder.embed(load_clean_reference(speaker))
        anchor_embedding = encoder.embed(load_anchor(speaker))
        for row, denoise in product(group.itertuples(), config.experiment.denoise):
            key = condition_id(speaker, row.duration_s, row.snr, denoise)
            if key in store.keys:
                continue
            source = load_audio(DATASET_DIR / row.path)
            clean = load_audio(DATASET_DIR / speaker / f"ref_{row.duration_s:02d}s_clean.wav")
            prepared = preprocessor(source, denoise=denoise, strict=False)
            path = save_wav(RUN_DIR / "prepared" / f"{key}.wav", prepared.audio)
            embedding = encoder.embed(prepared.audio)
            enhanced = denoiser(source) if denoise else source
            store.append(
                {
                    "key": key,
                    "speaker": speaker,
                    "language": row.language,
                    "gender": row.gender,
                    "duration_s": row.duration_s,
                    "snr": row.snr,
                    "noise": None if row.snr == "clean" else row.noise,
                    "denoise": denoise,
                    "path": path.relative_to(RUN_DIR).as_posix(),
                    "reference_text": transcriber.transcribe(prepared.audio, row.language),
                    "input_similarity_clean": cosine(clean_embedding, embedding),
                    "input_similarity_anchor": cosine(anchor_embedding, embedding),
                    "si_sdr_db": si_sdr(enhanced.samples, clean.samples),
                    **prepared.report.to_dict(),
                }
            )
        print(f"{speaker}: {len(store.keys)}", flush=True)


def synthesize(engine_name: str) -> None:
    config = get_config()
    prepared = JsonlStore(PREPARED).frame()
    phrases = phrase_by_speaker(prepared[["speaker", "language"]].drop_duplicates())
    store = JsonlStore(RUN_DIR / f"synthesis_{engine_name}.jsonl")
    engine = create_engine(engine_name, config.tts)
    batch_size = BATCH_SIZE if isinstance(engine, Qwen3Engine) else 1
    started = time.time()
    for speaker, group in prepared[~prepared.key.isin(store.keys)].groupby("speaker"):
        for start in range(0, len(group), batch_size):
            batch = list(group.iloc[start : start + batch_size].itertuples())
            text, language = phrases[speaker], batch[0].language
            references = [VoiceReference(load_audio(RUN_DIR / row.path), row.reference_text or None) for row in batch]
            if batch_size == 1:
                outputs = [engine.synthesize(text, language, references[0], config.tts.seed).audio]
            else:
                torch.manual_seed(config.tts.seed)
                outputs = [Audio(*item) for item in engine.generate_batch([text] * len(batch), language, references)]
            for row, audio in zip(batch, outputs, strict=True):
                path = save_wav(RUN_DIR / engine_name / f"{row.key}.wav", audio)
                store.append(
                    {
                        "key": row.key,
                        "engine": engine_name,
                        "text": text,
                        "output": path.relative_to(RUN_DIR).as_posix(),
                        "output_duration_s": audio.duration_s,
                    }
                )
        torch.cuda.empty_cache()
        print(f"{engine_name}: {len(store.keys)}/{len(prepared)}, {time.time() - started:.0f} с", flush=True)


def score(engine_name: str) -> None:
    config = get_config()
    prepared = JsonlStore(PREPARED).frame().set_index("key")
    synthesis = JsonlStore(RUN_DIR / f"synthesis_{engine_name}.jsonl").frame()
    store = JsonlStore(RUN_DIR / f"scores_{engine_name}.jsonl")
    encoder = SpeakerEncoder(config.evaluation.speaker_model)
    transcriber = Transcriber(config.evaluation.asr_model, config.evaluation.asr_compute_type)
    embeddings = {}
    for row in synthesis.itertuples():
        if row.key in store.keys:
            continue
        meta = prepared.loc[row.key]
        if meta.speaker not in embeddings:
            clean = load_clean_reference(meta.speaker)
            embeddings[meta.speaker] = (
                encoder.embed(clean),
                encoder.embed(load_anchor(meta.speaker)),
                f0_contour(clean),
            )
        clean_embedding, anchor_embedding, clean_f0 = embeddings[meta.speaker]
        audio = load_audio(RUN_DIR / row.output)
        embedding = encoder.embed(audio)
        transcript = transcriber.transcribe(audio, meta.language)
        f0 = f0_contour(audio)
        store.append(
            {
                "key": row.key,
                "similarity": cosine(clean_embedding, embedding),
                "similarity_anchor": cosine(anchor_embedding, embedding),
                "wer": word_error_rate(row.text, transcript, meta.language),
                "cer": char_error_rate(row.text, transcript, meta.language),
                "transcript": transcript,
                "f0_median_hz": f0.median_hz,
                "f0_reference_hz": clean_f0.median_hz,
                "f0_shift_semitones": f0_shift_semitones(clean_f0, f0),
                "f0_spread_semitones": f0.spread_semitones,
            }
        )
        if len(store.keys) % 64 == 0:
            print(f"{engine_name}: оценено {len(store.keys)}/{len(synthesis)}", flush=True)


def benchmark_speed(engine_name: str) -> None:
    config = get_config()
    store = JsonlStore(RUN_DIR / "speed.jsonl")
    engine = create_engine(engine_name, config.tts)
    prepared = JsonlStore(PREPARED).frame()
    selection = prepared[(prepared.duration_s == 10) & (prepared.snr == "clean") & ~prepared.denoise]
    engine.load()
    for language, text in SPEED_TEXT.items():
        row = selection[selection.language == language].iloc[0]
        reference = VoiceReference(load_audio(RUN_DIR / row.path), row.reference_text)
        engine.synthesize(text, language, reference, seed=0)
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(SPEED_REPEATS):
            result = engine.synthesize(text, language, reference, seed=repeat + 1)
            store.append(
                {
                    "key": f"{engine_name}_{language}_{repeat}",
                    "engine": engine_name,
                    "language": language,
                    "duration_s": result.audio.duration_s,
                    "generation_time_s": result.generation_time_s,
                    "rtf": result.rtf,
                    "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Серия экспериментов: длительность × шум × очистка")
    parser.add_argument("stage", choices=["prepare", "synthesize", "score", "speed"])
    parser.add_argument("--engine", choices=["xtts", "qwen3"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        return
    if not args.engine:
        parser.error("Для этого этапа нужен --engine")
    {"synthesize": synthesize, "score": score, "speed": benchmark_speed}[args.stage](args.engine)


if __name__ == "__main__":
    main()
