"""Read an EPUB, walk its spine, and extract clean per-chapter text."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import ebooklib
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from ebooklib import epub

# EPUB documents are XHTML; parsing them with the (faster, more lenient) lxml
# HTML parser is intentional, so silence bs4's "looks like XML" advisory.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


@dataclass
class Chapter:
    index: int          # 1-based position in the final audiobook
    title: str
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class Book:
    title: str
    author: str
    chapters: list[Chapter] = field(default_factory=list)


# Collapse runs of spaces/tabs but keep paragraph breaks (blank lines).
_INLINE_WS = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n\s*\n\s*\n+")


def _clean_text(raw_html: bytes) -> tuple[str, str]:
    """Return (title, body_text) extracted from one XHTML document."""
    soup = BeautifulSoup(raw_html, "lxml")

    # Drop non-spoken content.
    for tag in soup(["script", "style", "head", "sup", "sub"]):
        tag.decompose()

    # The first heading usually names the chapter.
    heading = soup.find(["h1", "h2", "h3", "h4"])
    title = heading.get_text(" ", strip=True) if heading else ""

    # Use newlines between block elements so paragraphs stay separated.
    text = soup.get_text("\n")

    # Normalise whitespace: trim each line, collapse inline runs,
    # and squeeze 3+ blank lines down to a single paragraph break.
    lines = [_INLINE_WS.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = _BLANK_LINES.sub("\n\n", text).strip()

    return title, text


def _first_metadata(book: epub.EpubBook, name: str, default: str) -> str:
    values = book.get_metadata("DC", name)
    if values and values[0] and values[0][0]:
        return str(values[0][0]).strip()
    return default


def parse_epub(path: str, min_chars: int = 200) -> Book:
    """Parse an EPUB into an ordered list of chapters.

    Documents shorter than ``min_chars`` (covers, title pages, the table of
    contents, copyright notices) are skipped so they don't become tiny tracks.
    """
    with warnings.catch_warnings():
        # ebooklib emits assorted FutureWarning/UserWarning on read; quiet them.
        warnings.simplefilter("ignore")
        book = epub.read_epub(path, options={"ignore_ncx": True})

    title = _first_metadata(book, "title", "Audiobook")
    author = _first_metadata(book, "creator", "Unknown")

    chapters: list[Chapter] = []
    index = 0
    for spine_id, _linear in book.spine:
        item = book.get_item_with_id(spine_id)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        chapter_title, body = _clean_text(item.get_content())
        if len(body) < min_chars:
            continue

        index += 1
        if not chapter_title:
            chapter_title = f"Rozdział {index}"
        chapters.append(Chapter(index=index, title=chapter_title, text=body))

    return Book(title=title, author=author, chapters=chapters)
