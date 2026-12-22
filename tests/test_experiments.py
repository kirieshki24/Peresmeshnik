import numpy as np
import pandas as pd
import pytest

from peresmeshnik.experiments.analyze import denoise_effect, holm, summarize
from peresmeshnik.experiments.common import JsonlStore, condition_id, phrase_by_speaker, snr_label
from peresmeshnik.experiments.extras import insert_pauses


def results_frame() -> pd.DataFrame:
    rows = [
        {"engine": "xtts", "speaker": f"s{speaker}", "snr": snr, "denoise": denoise, "similarity": base + 0.1 * denoise}
        for speaker, base in enumerate(np.linspace(0.4, 0.6, 8))
        for snr in ("clean", "10")
        for denoise in (False, True)
    ]
    return pd.DataFrame(rows)


def test_holm_matches_known_example():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02])


def test_denoise_effect_is_paired():
    effect = denoise_effect(results_frame(), "similarity")
    assert effect["delta"].to_numpy() == pytest.approx([0.1, 0.1])
    assert (effect["improved_speakers"] == 8).all()


def test_summary_interval_contains_mean():
    table = summarize(results_frame(), ["engine", "snr"], ["similarity"])
    assert ((table.similarity_low < table.similarity) & (table.similarity < table.similarity_high)).all()


def test_store_survives_restart(tmp_path):
    store = JsonlStore(tmp_path / "run.jsonl")
    store.append({"key": "a", "value": 1})
    assert JsonlStore(tmp_path / "run.jsonl").keys == {"a"}


def test_condition_labels():
    assert snr_label(float("nan")) == "clean"
    assert snr_label(10.0) == "10"
    assert condition_id("ru_f01", 5, "10", True) == "ru_f01_05s_10_demucs"


def test_phrases_are_unique_within_language():
    speakers = pd.DataFrame({"speaker": [f"ru_{i:02d}" for i in range(12)], "language": "ru"})
    assert len(set(phrase_by_speaker(speakers).values())) == 12


def test_inserted_pauses_are_labelled(tone):
    audio, labels = insert_pauses(tone)
    assert len(audio.samples) == len(labels)
    assert np.abs(audio.samples[~labels]).max() == 0
