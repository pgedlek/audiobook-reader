"""Read an EPUB, walk its spine, and extract clean per-chapter text."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import ebooklib
from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning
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


# Elements that start a new paragraph. Everything else (span, em, a...) is inline.
_BLOCKS = [
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "section",
    "article", "tr", "dt", "dd", "pre", "figure", "figcaption", "hr",
]
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\ufeff]")  # soft hyphens, zero-width
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def _clean_text(raw_html: bytes) -> tuple[str, str]:
    """Return (title, body_text) from one XHTML document.

    Paragraphs in ``body_text`` are separated by a blank line.
    """
    soup = BeautifulSoup(raw_html, "lxml")

    # Drop non-spoken content.
    for tag in soup(["script", "style", "head", "sup", "sub"]):
        tag.decompose()

    # Line breaks in the source are just spaces; real breaks come from the tags.
    for node in soup.find_all(string=True):
        if type(node) is NavigableString:  # not comments, doctype...
            node.replace_with(re.sub(r"\s+", " ", _INVISIBLE.sub("", node)))

    # The first heading usually names the chapter.
    heading = soup.find(["h1", "h2", "h3", "h4"])
    title = heading.get_text(" ", strip=True) if heading else ""

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(_BLOCKS):
        block.insert_before("\n\n")
        block.insert_after("\n\n")

    paragraphs = (
        "\n".join(" ".join(line.split()) for line in part.strip().splitlines())
        for part in _PARAGRAPH_BREAK.split(soup.get_text())
    )
    text = "\n\n".join(p for p in paragraphs if p)

    return title, text


def _first_metadata(book: epub.EpubBook, name: str, default: str) -> str:
    values = book.get_metadata("DC", name)
    if values and values[0] and values[0][0]:
        return str(values[0][0]).strip()
    return default


def parse_epub(path: str, min_chars: int = 200, split_chapters: bool = True) -> Book:
    """Parse an EPUB into an ordered list of chapters.

    Documents shorter than ``min_chars`` (covers, title pages, the table of
    contents, copyright notices) are skipped so they don't become tiny tracks.

    With ``split_chapters=False`` the whole file, short documents included, is
    one chapter: for an EPUB that already holds just a single chapter.
    """
    with warnings.catch_warnings():
        # ebooklib emits assorted FutureWarning/UserWarning on read; quiet them.
        warnings.simplefilter("ignore")
        book = epub.read_epub(path, options={"ignore_ncx": True})

    title = _first_metadata(book, "title", "Audiobook")
    author = _first_metadata(book, "creator", "Unknown")

    chapters: list[Chapter] = []
    index = 0
    for spine_id, linear in book.spine:
        if linear == "no":  # side content reached by links, e.g. footnotes
            continue
        item = book.get_item_with_id(spine_id)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        chapter_title, body = _clean_text(item.get_content())
        if len(body) < (min_chars if split_chapters else 1):
            continue

        index += 1
        if not chapter_title:
            chapter_title = f"Rozdział {index}"
        chapters.append(Chapter(index=index, title=chapter_title, text=body))

    if not split_chapters and chapters:
        text = "\n\n".join(c.text for c in chapters)
        chapters = [Chapter(index=1, title=title, text=text)]

    return Book(title=title, author=author, chapters=chapters)
