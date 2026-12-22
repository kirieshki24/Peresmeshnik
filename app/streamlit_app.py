from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from peresmeshnik.audio import Audio, load_audio
from peresmeshnik.config import OUTPUTS_DIR, REPORTS_DIR, get_config
from peresmeshnik.errors import PeresmeshnikError
from peresmeshnik.evaluation.plots import spectrogram_figure
from peresmeshnik.service import CloningResult, VoiceCloner
from peresmeshnik.tts.base import LANGUAGES
from peresmeshnik.tts.registry import ENGINES
from peresmeshnik.watermark import detect_watermark

CONFIG = get_config()
ENGINE_TITLES = {name: engine.title for name, engine in ENGINES.items()}
DEFAULT_TEXTS = {
    "ru": "Сегодня вечером над городом прошёл сильный дождь, и улицы быстро опустели.",
    "en": "The weather changed quickly, and we had to finish our walk before the rain.",
}
EXAMPLES_DIR = Path(__file__).parent / "examples"


@st.cache_resource(show_spinner=False)
def get_cloner() -> VoiceCloner:
    return VoiceCloner()


EXPERIMENT_FIGURES = {
    "duration": "Длительность образца",
    "noise_similarity": "Сходство диктора при шуме",
    "noise_wer": "Разборчивость при шуме",
    "denoise_effect": "Прирост сходства от Demucs",
    "heatmaps": "Сходство во всех условиях",
    "enhancement": "Качество очистки образца",
}


def reference_input() -> tuple[bytes | None, str]:
    examples = sorted(EXAMPLES_DIR.glob("*.wav"), reverse=True)
    sources = ["Микрофон", "Файл"] + (["Пример"] if examples else [])
    source = st.segmented_control("Образец голоса", sources, default="Микрофон", required=True)
    if source == "Пример":
        path = st.selectbox("Запись", examples, format_func=lambda p: p.stem)
        st.audio(str(path))
        return path.read_bytes(), "ru" if path.stem.startswith("Русский") else "en"
    if source == "Файл":
        upload = st.file_uploader("WAV, MP3 или OGG, 3–15 секунд", type=["wav", "mp3", "ogg", "flac"])
    else:
        upload = st.audio_input("Запишите 5–15 секунд речи", sample_rate=48000)
    language = st.selectbox("Язык образца", LANGUAGES, format_func=LANGUAGES.get)
    return (upload.getvalue() if upload else None), language


def show_result(result: CloningResult, source: Audio) -> None:
    quality = result.quality
    st.subheader(ENGINE_TITLES[result.engine])
    st.audio(result.audio.samples, sample_rate=result.audio.sample_rate)

    similarity_target = CONFIG.evaluation.similarity_threshold
    wer_target = CONFIG.evaluation.wer_threshold
    columns = st.columns(4)
    columns[0].metric(
        "Сходство", f"{quality.speaker_similarity:.2f}", f"{quality.speaker_similarity - similarity_target:+.2f} к цели"
    )
    columns[1].metric(
        "WER", f"{quality.wer:.0%}", f"{(quality.wer - wer_target) * 100:+.0f} п.п. к цели", delta_color="inverse"
    )
    columns[2].metric(
        "RTF", f"{quality.rtf:.2f}", f"{quality.generation_time_s:.1f} с", delta_color="off", delta_arrow="off"
    )
    columns[3].metric(
        "Сдвиг F0",
        f"{quality.f0_shift_semitones:+.1f} пт",
        f"{quality.f0_synthesized_hz:.0f} Гц",
        delta_color="off",
        delta_arrow="off",
    )

    figure = spectrogram_figure(
        {"Исходный образец": source, "После предобработки": result.reference.audio, "Синтез": result.audio}
    )
    st.pyplot(figure)
    plt.close(figure)
    with st.expander("Расшифровка и отчёт"):
        st.write(f"**Whisper услышал:** {quality.transcript}")
        if result.reference_text:
            st.write(f"**Текст образца:** {result.reference_text}")
        st.json(result.to_dict(), expanded=False)

    wav, _ = result.save(OUTPUTS_DIR / "app", f"{datetime.now():%Y%m%d_%H%M%S}_{result.engine}")
    left, right = st.columns(2)
    left.download_button("Скачать WAV", wav.read_bytes(), wav.name, "audio/wav", key=f"wav_{result.engine}")
    right.download_button(
        "Скачать JSON",
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        f"{wav.stem}.json",
        "application/json",
        key=f"json_{result.engine}",
    )


def synthesis_tab() -> None:
    left, right = st.columns([2, 3], gap="large")
    with left:
        payload, reference_language = reference_input()
        denoise = st.toggle("Очистка от шума (Demucs)", value=True)
        language = st.selectbox("Язык синтеза", LANGUAGES, format_func=LANGUAGES.get)
        text = st.text_area(
            "Текст", DEFAULT_TEXTS[language], max_chars=CONFIG.tts.max_text_chars, key=f"text_{language}"
        )
        engines = st.pills(
            "Модель",
            list(ENGINES),
            selection_mode="multi",
            default=[CONFIG.tts.default_engine],
            format_func=ENGINE_TITLES.get,
        )
        consent = st.checkbox("Диктор согласен на клонирование голоса")
        ready = bool(payload and engines and consent)
        start = st.button("Озвучить", type="primary", disabled=not ready, width="stretch")

    with right:
        if start:
            run_synthesis(payload, text, language, reference_language, engines, denoise)
        for item in st.session_state.get("results", []):
            show_result(*item)
        if not st.session_state.get("results"):
            st.info("Добавьте образец голоса, подтвердите согласие диктора и нажмите «Озвучить».")


def run_synthesis(
    payload: bytes, text: str, language: str, reference_language: str, engines: list[str], denoise: bool
) -> None:
    st.session_state["results"] = []
    for engine in engines:
        try:
            with st.spinner(f"{ENGINE_TITLES[engine]}: синтез и оценка…"):
                source = load_audio(io.BytesIO(payload))
                result = get_cloner().clone(
                    source, text, language, engine=engine, denoise=denoise, reference_language=reference_language
                )
            st.session_state["results"].append((result, source))
        except PeresmeshnikError as error:
            st.error(str(error))


def experiments_tab() -> None:
    path = REPORTS_DIR / "tables" / "by_snr.csv"
    if not path.exists():
        st.info("Результаты появятся после запуска серии экспериментов.")
        return
    table = pd.read_csv(path)
    table["engine"] = table["engine"].map(ENGINE_TITLES)
    table["denoise"] = table["denoise"].map({True: "с Demucs", False: "без очистки"})
    table["snr"] = table["snr"].replace({"clean": "чистый"})
    table["wer"] *= 100
    st.dataframe(
        table[["engine", "denoise", "snr", "n", "similarity", "wer"]],
        hide_index=True,
        height="content",
        column_config={
            "engine": "Модель",
            "denoise": "Предобработка",
            "snr": "SNR образца, дБ",
            "n": "Записей",
            "similarity": st.column_config.NumberColumn("Сходство", format="%.3f"),
            "wer": st.column_config.NumberColumn("WER, %", format="%.1f"),
        },
    )
    for name, title in EXPERIMENT_FIGURES.items():
        figure = REPORTS_DIR / "figures" / f"{name}.png"
        if figure.exists():
            st.subheader(title)
            st.image(str(figure), width=900)


def watermark_tab() -> None:
    st.write("Каждый синтезированный файл содержит скрытый водяной знак и метаданные о синтезе.")
    uploaded = st.file_uploader("Проверить аудиофайл", type=["wav", "mp3", "ogg", "flac"], key="watermark")
    if not uploaded:
        return
    try:
        verdict = detect_watermark(load_audio(uploaded))
    except PeresmeshnikError as error:
        st.error(str(error))
        return
    if verdict.detected:
        st.warning(f"Запись синтезирована «Пересмешником» (оценка {verdict.score}).")
    else:
        st.success(f"Водяной знак не найден (оценка {verdict.score}).")


def main() -> None:
    st.set_page_config(page_title="Пересмешник", page_icon="🐦", layout="wide")
    st.title("Пересмешник")
    st.caption("Синтез речи с переносом тембра по короткому образцу голоса")
    synthesis, experiments, watermark = st.tabs(["Озвучивание", "Эксперименты", "Проверка записи"])
    with synthesis:
        synthesis_tab()
    with experiments:
        experiments_tab()
    with watermark:
        watermark_tab()


main()
