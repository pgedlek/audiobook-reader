"""Tie parsing, synthesis, encoding and tagging into one audiobook build."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Iterator

from .audio import encode_pcm_to_mp3, tag_mp3
from .epub_parser import Book, parse_epub
from .textnorm import normalize
from .tts import SpeechEngine

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_filename(name: str, max_len: int = 80) -> str:
    name = _UNSAFE.sub("", name).strip().rstrip(".")
    name = re.sub(r"\s+", " ", name)
    return name[:max_len].strip() or "chapter"


@dataclass
class ChapterResult:
    index: int
    total: int
    title: str
    path: Path


def build_audiobook(
    epub_path: str | Path,
    out_dir: str | Path,
    tts: SpeechEngine,
    *,
    bitrate: int = 64,
    min_chars: int = 200,
    split_chapters: bool = True,
    sentence_pause: float = 0.3,
    paragraph_pause: float = 0.8,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> Iterator[ChapterResult]:
    """Generate one MP3 per chapter, yielding a result after each is written.

    With ``split_chapters=False`` the whole EPUB becomes one MP3 with its name.

    ``on_progress(chapter, total, fraction)`` is called while a chapter renders.
    """
    book: Book = parse_epub(str(epub_path), min_chars=min_chars, split_chapters=split_chapters)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(book.chapters)
    for chapter in book.chapters:
        if split_chapters:
            filename = f"{chapter.index:02d} - {_safe_filename(chapter.title)}.mp3"
        else:
            filename = f"{Path(epub_path).stem}.mp3"
        out_path = out_dir / filename

        chunks = tts.synthesize_with_pauses(
            normalize(chapter.text),
            sentence_pause=sentence_pause,
            paragraph_pause=paragraph_pause,
            on_progress=on_progress and partial(on_progress, chapter.index, total),
        )
        encode_pcm_to_mp3(chunks, out_path, bitrate=bitrate)
        tag_mp3(
            out_path,
            title=chapter.title,
            album=book.title,
            artist=book.author,
            track=chapter.index,
            total_tracks=total,
        )

        yield ChapterResult(chapter.index, total, chapter.title, out_path)
