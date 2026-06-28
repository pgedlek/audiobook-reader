"""Command-line entry point: EPUB in, per-chapter MP3 audiobook out."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .epub_parser import parse_epub
from .pipeline import build_audiobook
from .tts import DEFAULT_VOICE, PiperTTS, ensure_voice

DEFAULT_VOICES_DIR = Path.home() / ".local" / "share" / "piper-voices"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audiobook-reader",
        description="Convert an EPUB ebook into per-chapter MP3 files using "
        "offline Piper TTS (Polish by default).",
    )
    parser.add_argument("epub", type=Path, help="path to the input .epub file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output directory for MP3 files (default: ./<book title>)",
    )

    voice = parser.add_argument_group("voice")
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


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.epub.is_file():
        print(f"error: EPUB not found: {args.epub}", file=sys.stderr)
        return 2

    # Inspect-only mode: handy for checking chapter splitting before a long run.
    if args.list_chapters:
        book = parse_epub(str(args.epub), min_chars=args.min_chars)
        print(f'"{book.title}" — {book.author}')
        print(f"{len(book.chapters)} chapter(s):")
        for ch in book.chapters:
            print(f"  {ch.index:02d}. {ch.title}  ({ch.char_count:,} chars)")
        return 0

    out_dir = args.output
    if out_dir is None:
        book = parse_epub(str(args.epub), min_chars=args.min_chars)
        out_dir = Path(book.title.strip() or args.epub.stem)

    # Resolve the voice model (download on first use unless a local model given).
    if args.model is not None:
        model_path = args.model
        if not model_path.is_file():
            print(f"error: model not found: {model_path}", file=sys.stderr)
            return 2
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

    print(f"Writing MP3 files to: {out_dir}")
    count = 0
    for result in build_audiobook(
        args.epub,
        out_dir,
        tts,
        bitrate=args.bitrate,
        min_chars=args.min_chars,
        sentence_pause=args.sentence_pause,
        paragraph_pause=args.paragraph_pause,
    ):
        count += 1
        print(f"  [{result.index}/{result.total}] {result.path.name}")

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
