# Пересмешник

Синтез речи с переносом тембра по короткому образцу голоса (Zero-Shot TTS) в условиях акустических помех. Прототип очищает запись, озвучивает текст голосом диктора и сразу измеряет качество результата.

## Возможности

- образец 3–15 секунд: WAV, MP3, OGG или запись с микрофона;
- предобработка: шумоподавление Demucs, обрезка пауз Silero VAD, нормализация громкости;
- две модели синтеза: XTTS-v2 и Qwen3-TTS, русский и английский языки;
- метрики: сходство голосов (ECAPA-TDNN), WER (Faster-Whisper), RTF, контур F0, мел-спектрограммы;
- пометка синтезированной речи: метаданные WAV и скрытый водяной знак;
- серия экспериментов «длительность × шум × очистка» со статистикой и графиками.

## Структура

```
app/                          веб-интерфейс Streamlit
configs/                      параметры моделей, пороги, контрольные фразы
src/peresmeshnik/
  audio.py                    чтение, громкость, смешивание с заданным SNR
  preprocessing/              Demucs, Silero VAD, общий конвейер
  tts/                        единый интерфейс моделей синтеза
  evaluation/                 сходство, WER, F0, спектрограммы
  dataset/                    сборка контрольного датасета
  experiments/                прогон, анализ, дополнительные проверки
  service.py                  оркестратор VoiceCloner
  watermark.py                водяной знак и метаданные
reports/                      таблицы и графики экспериментов
tests/                        pytest
```

## Установка

Нужны Python 3.11 или 3.12 и видеокарта NVIDIA от 8 ГБ. PyTorch собран с CUDA 12.8.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -e ".[dev]"
```

Веса Qwen3-TTS, Whisper, ECAPA-TDNN и Demucs скачиваются при первом запуске. XTTS-v2 распространяется по некоммерческой лицензии CPML, её нужно принять явно:

```powershell
.venv\Scripts\peresmeshnik download xtts --accept-cpml
```

## Запуск

```powershell
.venv\Scripts\peresmeshnik app
.venv\Scripts\peresmeshnik clone voice.wav "Привет, это проверка." --language ru --engine qwen3
.venv\Scripts\peresmeshnik preprocess noisy.mp3 clean.wav
.venv\Scripts\peresmeshnik check outputs\result.wav
```

## Эксперименты

```powershell
.venv\Scripts\python -m peresmeshnik.dataset.build
.venv\Scripts\python -m peresmeshnik.experiments.run prepare
.venv\Scripts\python -m peresmeshnik.experiments.run synthesize --engine qwen3
.venv\Scripts\python -m peresmeshnik.experiments.run score --engine qwen3
.venv\Scripts\python -m peresmeshnik.experiments.run speed --engine qwen3
.venv\Scripts\python -m peresmeshnik.experiments.analyze
.venv\Scripts\python -m peresmeshnik.experiments.extras vad
```

Для XTTS-v2 те же команды выполняются с `--engine xtts`. Прерванный прогон продолжается с места остановки.

Доступные дополнительные проверки: `vad`, `bounds`, `prompt_modes`, `watermark`, `background`. Быстрые тесты запускаются командой `pytest`, тест с загрузкой Qwen3-TTS – `pytest -m models`.

## Результаты

24 диктора, 1536 синтезов, RTX 5070 Ti. Сходство и WER указаны для чистых образцов от 5 секунд.

| Показатель | Порог | XTTS-v2 | Qwen3-TTS |
|---|---|---|---|
| Сходство диктора | ≥ 0,75 | 0,618 | **0,756** |
| WER | ≤ 10% | **2,4%** | **2,7%** |
| Прирост сходства от Demucs при SNR 10 дБ | ≥ 0,05 | 0,020 | −0,006 |
| RTF | ≤ 1,5 | **0,21** | **1,31** |

Demucs почти не влияет на сходство, но уменьшает фоновый шум в синтезированной речи. Таблицы и графики лежат в `reports/`, отчёт – в `report/`.

## Данные и лицензии

| Источник | Что используется | Лицензия |
|---|---|---|
| Common Voice 22.0 | русские голоса | CC0 |
| LibriSpeech test-clean | английские голоса | CC BY 4.0 |
| DEMAND | шум кафе и улицы | CC BY 4.0 |
| Kevin MacLeod, Vibe Ace | фоновая музыка | CC BY 3.0 |
| Qwen3-TTS | веса модели | Apache 2.0 |
| XTTS-v2 | веса модели | CPML, некоммерческая |

Клонируйте голос только с согласия диктора.

Образцы в `app/examples` собраны из Common Voice, LibriSpeech, DEMAND и композиции Vibe Ace.
