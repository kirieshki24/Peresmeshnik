from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from peresmeshnik.audio import load_audio, save_wav
from peresmeshnik.config import OUTPUTS_DIR, ROOT, get_config
from peresmeshnik.errors import PeresmeshnikError
from peresmeshnik.tts.base import LANGUAGES
from peresmeshnik.tts.registry import ENGINES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peresmeshnik", description="Zero-shot синтез речи по образцу голоса")
    commands = parser.add_subparsers(dest="command", required=True)

    clone = commands.add_parser("clone", help="озвучить текст голосом из образца")
    clone.add_argument("reference", type=Path)
    clone.add_argument("text")
    clone.add_argument("--language", choices=LANGUAGES, default="ru")
    clone.add_argument("--reference-language", choices=LANGUAGES)
    clone.add_argument("--reference-text")
    clone.add_argument("--engine", choices=ENGINES)
    clone.add_argument("--no-denoise", action="store_true")
    clone.add_argument("--seed", type=int)
    clone.add_argument("--output", type=Path, default=OUTPUTS_DIR)
    clone.add_argument("--name", default="result")

    preprocess = commands.add_parser("preprocess", help="очистить образец и обрезать паузы")
    preprocess.add_argument("reference", type=Path)
    preprocess.add_argument("output", type=Path)
    preprocess.add_argument("--no-denoise", action="store_true")

    check = commands.add_parser("check", help="проверить водяной знак в WAV-файле")
    check.add_argument("audio", type=Path)

    download = commands.add_parser("download", help="скачать веса XTTS-v2")
    download.add_argument("model", choices=["xtts"])
    download.add_argument("--accept-cpml", action="store_true", help="принять лицензию Coqui Public Model License")

    app = commands.add_parser("app", help="запустить веб-интерфейс")
    app.add_argument("--port", type=int, default=8501)
    return parser


def run_clone(args: argparse.Namespace) -> None:
    from peresmeshnik.service import VoiceCloner

    result = VoiceCloner().clone(
        load_audio(args.reference),
        args.text,
        args.language,
        engine=args.engine,
        denoise=not args.no_denoise,
        reference_text=args.reference_text,
        reference_language=args.reference_language,
        seed=args.seed,
    )
    wav, _ = result.save(args.output, args.name)
    print(json.dumps({"output": str(wav), **result.to_dict()}, ensure_ascii=False, indent=2))


def run_preprocess(args: argparse.Namespace) -> None:
    from peresmeshnik.preprocessing.pipeline import ReferencePreprocessor

    prepared = ReferencePreprocessor(get_config())(load_audio(args.reference), denoise=not args.no_denoise)
    save_wav(args.output, prepared.audio)
    print(json.dumps(prepared.report.to_dict(), ensure_ascii=False, indent=2))


def run_check(args: argparse.Namespace) -> None:
    from peresmeshnik.watermark import detect_watermark

    verdict = detect_watermark(load_audio(args.audio))
    print(json.dumps({"synthetic": verdict.detected, "score": verdict.score}))


def run_download(args: argparse.Namespace) -> None:
    from peresmeshnik.tts.xtts import XttsEngine

    if not args.accept_cpml:
        raise PeresmeshnikError(
            "XTTS-v2 распространяется по некоммерческой лицензии CPML (https://coqui.ai/cpml). "
            "Повторите команду с флагом --accept-cpml, если согласны с условиями"
        )
    print(XttsEngine(get_config().tts.xtts).download())


def run_app(args: argparse.Namespace) -> None:
    script = ROOT / "app" / "streamlit_app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(args.port)], check=False
    )


COMMANDS = {
    "clone": run_clone,
    "preprocess": run_preprocess,
    "check": run_check,
    "download": run_download,
    "app": run_app,
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        COMMANDS[args.command](args)
    except PeresmeshnikError as error:
        sys.exit(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
