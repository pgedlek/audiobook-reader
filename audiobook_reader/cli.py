"""Command-line entry point: EPUB in, per-chapter MP3 audiobook out."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import omnivoice
from .epub_parser import parse_epub
from .pipeline import build_audiobook
from .tts import DEFAULT_VOICE, PiperTTS, SpeechEngine, ensure_voice

DEFAULT_VOICES_DIR = Path.home() / ".local" / "share" / "piper-voices"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiobook-reader",
        description="Convert an EPUB ebook into per-chapter MP3 files using "
        "offline Polish text-to-speech.",
    )
    parser.add_argument("epub", type=Path, help="path to the input .epub file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output directory for MP3 files (default: ./<book title>)",
    )

    engine = parser.add_argument_group("engine")
    engine.add_argument(
        "-e",
        "--engine",
        choices=["piper", "omnivoice"],
        default="piper",
        help="piper: fast; omnivoice: clearest speech, much slower, needs an "
        "NVIDIA GPU and scripts/setup-omnivoice.sh (default: piper)",
    )
    engine.add_argument(
        "--fast",
        action="store_true",
        help="omnivoice only: nearly twice as fast, may slur an occasional word",
    )

    voice = parser.add_argument_group("piper voice (ignored by omnivoice)")
    voice.add_argument(
        "-v",
        "--voice",
        default=DEFAULT_VOICE,
        help=f"Piper voice name to download/use (default: {DEFAULT_VOICE})",
    )
    voice.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="path to a local Piper .onnx model (overrides --voice)",
    )
    voice.add_argument(
        "--voices-dir",
        type=Path,
        default=DEFAULT_VOICES_DIR,
        help=f"where downloaded voices are cached (default: {DEFAULT_VOICES_DIR})",
    )
    voice.add_argument(
        "--cuda",
        action="store_true",
        help="run synthesis on an NVIDIA GPU (requires onnxruntime-gpu + CUDA)",
    )

    audio = parser.add_argument_group("audio")
    audio.add_argument(
        "-b", "--bitrate", type=int, default=64, help="MP3 bitrate in kbps (default: 64)"
    )
    audio.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="speech rate: >1.0 slower, <1.0 faster (default: voice default)",
    )
    audio.add_argument(
        "--sentence-pause",
        type=float,
        default=0.3,
        help="seconds of silence between sentences (default: 0.3, 0 to disable)",
    )
    audio.add_argument(
        "--paragraph-pause",
        type=float,
        default=0.8,
        help="seconds of silence between paragraphs (default: 0.8)",
    )

    parser.add_argument(
        "--no-split",
        dest="split_chapters",
        action="store_false",
        help="make one MP3 from the whole file, e.g. an EPUB already split into chapters",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=200,
        help="skip documents shorter than this many characters (default: 200)",
    )
    parser.add_argument(
        "--list-chapters",
        action="store_true",
        help="only list detected chapters and exit (no audio is generated)",
    )
    return parser


def _load_piper(args: argparse.Namespace) -> PiperTTS | None:
    # Resolve the voice model (download on first use unless a local model given).
    if args.model is not None:
        model_path = args.model
        if not model_path.is_file():
            print(f"error: model not found: {model_path}", file=sys.stderr)
            return None
    else:
        print(f"Loading voice '{args.voice}' (downloading if needed)...")
        model_path = ensure_voice(args.voice, args.voices_dir)

    tts = PiperTTS(model_path, length_scale=args.length_scale, use_cuda=args.cuda)
    if args.cuda:
        if tts.using_cuda:
            print("GPU acceleration: CUDA enabled.")
        else:
            print(
                "warning: --cuda requested but the CUDA provider could not be "
                "loaded; falling back to CPU. This usually means the CPU "
                "onnxruntime got reinstalled over onnxruntime-gpu. Fix with:\n"
                "    bash scripts/enable-gpu.sh",
                file=sys.stderr,
            )
    return tts


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.epub.is_file():
        print(f"error: EPUB not found: {args.epub}", file=sys.stderr)
        return 2

    # Inspect-only mode: handy for checking chapter splitting before a long run.
    if args.list_chapters:
        book = parse_epub(str(args.epub), args.min_chars, args.split_chapters)
        print(f'"{book.title}" — {book.author}')
        print(f"{len(book.chapters)} chapter(s):")
        for ch in book.chapters:
            print(f"  {ch.index:02d}. {ch.title}  ({ch.char_count:,} chars)")
        return 0

    out_dir = args.output
    if out_dir is None:
        book = parse_epub(str(args.epub), args.min_chars, args.split_chapters)
        out_dir = Path(book.title.strip() or args.epub.stem)

    if args.engine == "omnivoice":
        if not omnivoice.is_installed():
            print(
                "error: OmniVoice is not set up. Run:\n    bash scripts/setup-omnivoice.sh",
                file=sys.stderr,
            )
            return 2
        print("Loading OmniVoice (takes up to a minute)...")
        tts = omnivoice.OmniVoiceTTS(length_scale=args.length_scale, fast=args.fast)
    else:
        tts = _load_piper(args)
        if tts is None:
            return 2

    try:
        return _render(args, tts, out_dir)
    finally:
        tts.close()


def _render(args: argparse.Namespace, tts: SpeechEngine, out_dir: Path) -> int:
    def show_progress(chapter: int, total: int, fraction: float) -> None:
        print(f"\r  [{chapter}/{total}] {fraction:4.0%}", end="", flush=True)

    print(f"Writing MP3 files to: {out_dir}")
    count = 0
    for result in build_audiobook(
        args.epub,
        out_dir,
        tts,
        bitrate=args.bitrate,
        min_chars=args.min_chars,
        split_chapters=args.split_chapters,
        sentence_pause=args.sentence_pause,
        paragraph_pause=args.paragraph_pause,
        on_progress=show_progress if sys.stdout.isatty() else None,
    ):
        count += 1
        start = "\r" if sys.stdout.isatty() else ""
        print(f"{start}  [{result.index}/{result.total}] {result.path.name}")

    if count == 0:
        print(
            "No chapters were generated. Try lowering --min-chars to include "
            "shorter sections.",
            file=sys.stderr,
        )
        return 1

    print(f"Done — {count} chapter(s) written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
