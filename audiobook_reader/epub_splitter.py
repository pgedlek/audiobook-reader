"""Split an EPUB into one smaller EPUB per chapter.

Chapters come from the book's own table of contents, because files inside an
EPUB don't reliably match chapters: one file may hold several, or one chapter
may span several files. Formatting, images and linked footnotes are kept. Fonts
are left out by default: a copy in every chapter can multiply the book's size.
"""

from __future__ import annotations

import copy
import html
import mimetypes
import posixpath
import re
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from xml.sax.saxutils import escape, quoteattr

from lxml import etree

# Table-of-contents entries that aren't part of the story.
_NOT_A_CHAPTER = re.compile(
    r"okładka|(strona|karta) (tytułowa|redakcyjna)|spis treści|dedykacja|motto|przypisy|"
    r"kolofon|stopka|prawa autorskie|bibliografia|indeks|o autor|wesprzyj|reklama|"
    r"cover|title ?page|(table of )?contents|dedication|(foot|end)?notes|copyright|"
    r"colophon|imprint|index|bibliography|about the",
    re.IGNORECASE,
)
_NOTES = re.compile(r"przypis|note|annot", re.IGNORECASE)
_PART = re.compile(r"(część|księga|tom|part|book|volume)\b", re.IGNORECASE)
_MIN_CHAPTER_CHARS = 200
_CSS_URL = re.compile(r"""url\(\s*['"]?([^'")]+)|@import\s+['"]([^'"]+)""")
_FONT_FACE = re.compile(rb"@font-face\s*\{[^}]*\}")
_FONT_FILES = (".ttf", ".otf", ".woff", ".woff2")
_DOCUMENT_TYPES = {"application/xhtml+xml", "text/html"}


def short_name(stem: str, limit: int = 50) -> str:
    """Shorten a long file name, dropping trailing "(author) (site)" details first.

    Windows can't handle paths over 259 characters well: past that, browsers are
    given a legacy name ending in ".EPU" and refuse the file as "not an .epub".
    """
    if len(stem) <= limit:
        return stem
    stem = re.split(r"\s+(?:\(|\[|--\s)", stem, maxsplit=1)[0] or stem
    if len(stem) > limit:
        stem = stem[: limit + 1].rsplit(" ", 1)[0][:limit]
    return stem.rstrip(" .,;:-–_")


class SplitError(ValueError):
    """The EPUB can't be split; the message is meant for the user."""


@dataclass
class _Piece:
    """Part of one document: elements from ``start`` up to ``end``.

    Both are positions in document order; None means the document's own edge.
    """

    path: str
    start: int | None = None
    end: int | None = None


@dataclass
class Section:
    title: str
    pieces: list[_Piece]
    char_count: int = 0
    is_chapter: bool = False  # our guess; covers, footnotes etc. are not


def _parse(data: bytes) -> etree._Element | None:
    # XML knows only five named entities; without this "&nbsp;" would vanish.
    def numeric(m: re.Match) -> bytes:
        name = m[1].decode()
        if name in ("amp", "lt", "gt", "quot", "apos") or f"{name};" not in html.entities.html5:
            return m[0]
        return "".join(f"&#{ord(c)};" for c in html.entities.html5[f"{name};"]).encode()

    data = re.sub(rb"&([A-Za-z][A-Za-z0-9]*);", numeric, data)
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    return etree.fromstring(data, parser)


def _body(root: etree._Element) -> etree._Element:
    body = next(root.iter("{*}body"), None)
    return root if body is None else body


def _text(element: etree._Element) -> str:
    return " ".join(element.xpath("string()").replace("\u00ad", "").split())


def _extract(root: etree._Element, start: int | None, end: int | None) -> etree._Element:
    """Copy ``root``, keeping only what lies between two elements."""
    root = copy.deepcopy(root)
    nodes, body = list(root.iter()), _body(root)
    if end is not None:
        node = nodes[end]
        parent = node.getparent()
        for sibling in [node, *node.itersiblings()]:
            parent.remove(sibling)
        node = parent
        while node is not body:
            for sibling in list(node.itersiblings()):
                node.getparent().remove(sibling)
            node.tail = None
            node = node.getparent()
    if start is not None:
        node = nodes[start]
        while node is not body:
            parent = node.getparent()
            for sibling in list(node.itersiblings(preceding=True)):
                parent.remove(sibling)
            parent.text = None
            node = parent
    return root


class EpubSplitter:
    """Reads an EPUB; ``sections`` lists its parts in reading order."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            with zipfile.ZipFile(self.path) as zf:
                self._files = {n: zf.read(n) for n in zf.namelist() if not n.endswith("/")}
            container = _parse(self._files["META-INF/container.xml"])
            self._opf_path = next(container.iter("{*}rootfile")).get("full-path")
            self._read_package(_parse(self._files[self._opf_path]))
        except (zipfile.BadZipFile, KeyError, StopIteration, AttributeError) as exc:
            raise SplitError("This file is not a valid EPUB.") from exc
        except RuntimeError as exc:  # password-protected zip
            raise SplitError("This file is encrypted and can't be split.") from exc

        self._drop_encrypted()
        self._docs = {p: _parse(self._files[p]) for p in self._spine}
        self._docs = {p: root for p, root in self._docs.items() if root is not None}
        self._spine = [p for p in self._spine if p in self._docs]
        if not self._spine:
            raise SplitError("This EPUB has no readable text.")

        self.sections = self._find_sections(self._read_toc())
        if not any(s.is_chapter for s in self.sections):
            # No usable table of contents: treat every document as a section.
            self.sections = self._find_sections([("", p, "") for p in self._spine])

    # --- reading -----------------------------------------------------------

    def _resolve(self, href: str, base: str) -> tuple[str, str]:
        """Turn a link found in file ``base`` into (path inside the zip, fragment)."""
        parts = urlsplit(href.strip())
        if parts.scheme or parts.netloc:
            return "", ""
        path = unquote(parts.path)
        full = posixpath.normpath(posixpath.join(posixpath.dirname(base), path)) if path else base
        return full, unquote(parts.fragment)

    def _read_package(self, opf: etree._Element) -> None:
        self._version = "3.0" if (opf.get("version") or "").startswith("3") else "2.0"

        def metadata(name: str, default: str) -> str:
            element = next(opf.iter(f"{{http://purl.org/dc/elements/1.1/}}{name}"), None)
            return (element is not None and _text(element)) or default

        self.title = metadata("title", self.path.stem)
        self._author = metadata("creator", "")
        self._language = metadata("language", "pl")
        self._publisher = metadata("publisher", "")
        self._identifier = metadata("identifier", self.title)

        self._manifest: dict[str, tuple[str, str]] = {}  # path -> (media type, properties)
        by_id: dict[str, str] = {}
        for item in opf.iter("{*}item"):
            path, _ = self._resolve(item.get("href", ""), self._opf_path)
            by_id[item.get("id")] = path
            if path in self._files:
                self._manifest[path] = (item.get("media-type", ""), item.get("properties") or "")

        self._spine = list(dict.fromkeys(
            path
            for ref in opf.iter("{*}itemref")
            if (path := by_id.get(ref.get("idref"))) in self._manifest
            and self._manifest[path][0] in _DOCUMENT_TYPES
        ))
        self._nav = next((p for p, (_, pr) in self._manifest.items() if "nav" in pr.split()), None)
        self._ncx = next(
            (p for p, (kind, _) in self._manifest.items() if kind == "application/x-dtbncx+xml"), None
        )
        cover_id = next((m.get("content") for m in opf.iter("{*}meta") if m.get("name") == "cover"), None)
        self._cover = next(
            (p for p, (_, pr) in self._manifest.items() if "cover-image" in pr.split()),
            by_id.get(cover_id),
        )

    def _drop_encrypted(self) -> None:
        if "META-INF/encryption.xml" not in self._files:
            return
        root = _parse(self._files["META-INF/encryption.xml"])
        encrypted = {unquote(r.get("URI", "")) for r in root.iter("{*}CipherReference")}
        if encrypted & set(self._spine):
            raise SplitError("This EPUB is copy-protected (DRM), so it can't be split.")
        # Scrambled fonts are tied to the original book's id; readers use their own instead.
        for path in encrypted:
            self._files.pop(path, None)

    def _read_toc(self) -> list[tuple[str, str, str]]:
        """Return (title, document path, fragment) for each entry worth splitting at."""

        def from_nav(ol):
            entries = []
            for li in ol.iterfind("{*}li"):
                link, inner = li.find("{*}a"), li.find("{*}ol")
                label = link if link is not None else li.find("{*}span")
                entries.append((
                    _text(label) if label is not None else "",
                    link.get("href") if link is not None else None,
                    from_nav(inner) if inner is not None else [],
                ))
            return entries

        def from_ncx(parent):
            entries = []
            for point in parent.iterfind("{*}navPoint"):
                label, content = point.find("{*}navLabel"), point.find("{*}content")
                entries.append((
                    _text(label) if label is not None else "",
                    content.get("src") if content is not None else None,
                    from_ncx(point),
                ))
            return entries

        tree, base = [], ""
        if self._nav and (root := _parse(self._files[self._nav])) is not None:
            navs = list(root.iter("{*}nav"))
            toc = [n for n in navs if n.get("{http://www.idpf.org/2007/ops}type") == "toc"] or navs
            ol = toc[0].find(".//{*}ol") if toc else None
            tree, base = from_nav(ol) if ol is not None else [], self._nav
        if not tree and self._ncx and (root := _parse(self._files[self._ncx])) is not None:
            nav_map = next(root.iter("{*}navMap"), None)
            tree, base = from_ncx(nav_map) if nav_map is not None else [], self._ncx

        found: list[tuple[str, str, str]] = []

        def walk(entries):
            # Go below the top level only for "Part One" style groups, or when the
            # whole book hangs under one entry; deeper levels are usually subheadings.
            real = [e for e in entries if not _NOT_A_CHAPTER.match(e[0])]
            for title, href, children in entries:
                if href:
                    found.append((title, *self._resolve(href, base)))
                if children and (not href or len(real) == 1 or _PART.match(title)):
                    walk(children)

        walk(tree)
        return found

    def _locate(self, path: str, fragment: str) -> int | None:
        """Position of the element a chapter starts at; None if it's the document's start."""
        root = self._docs[path]
        nodes, body = list(root.iter()), _body(root)
        target = next(
            (n for n in nodes if fragment and fragment in (n.get("id"), n.get("name"))), None
        )
        if target is None or body not in target.iterancestors():
            return None
        # An anchor inside a heading must not cut the heading in half.
        for ancestor in target.iterancestors():
            if isinstance(ancestor.tag, str) and re.fullmatch(r"h[1-6]|p", etree.QName(ancestor).localname):
                target = ancestor
        position = nodes.index(target)
        return position if _text(_body(_extract(root, None, position))) else None

    def _find_sections(self, toc: list[tuple[str, str, str]]) -> list[Section]:
        starts: dict[tuple[int, int], str] = {}
        for title, path, fragment in toc:
            if path in self._docs:
                position = self._locate(path, fragment)
                starts[self._spine.index(path), -1 if position is None else position] = title
        # Whatever precedes the first entry is listed too, so nothing disappears silently.
        unlisted = bool(starts) and (0, -1) not in starts
        if unlisted:
            starts[0, -1] = ""

        ordered = sorted(starts)
        sections = []
        for number, (doc, position) in enumerate(ordered):
            last = number + 1 == len(ordered)
            next_doc, next_position = (len(self._spine), -1) if last else ordered[number + 1]
            pieces = [
                _Piece(
                    self._spine[d],
                    position if d == doc and position >= 0 else None,
                    next_position if d == next_doc else None,
                )
                for d in range(doc, next_doc + (next_position >= 0))
            ]
            bodies = [_body(_extract(self._docs[p.path], p.start, p.end)) for p in pieces]
            count = sum(len(_text(b)) for b in bodies)
            title = starts[doc, position]
            if not title and not count:
                continue  # just a cover image or blank page
            if not title:
                headings = (_text(h) for b in bodies for tag in ("h1", "h2", "h3") for h in b.iter(f"{{*}}{tag}"))
                title = next(filter(None, headings), "") or (
                    "Before the first chapter" if unlisted and number == 0 else f"Section {number + 1}"
                )
            sections.append(Section(
                title, pieces, count,
                is_chapter=count >= _MIN_CHAPTER_CHARS
                and not _NOT_A_CHAPTER.match(title)
                and not (unlisted and number == 0),
            ))
        return sections

    # --- writing -----------------------------------------------------------

    def write(
        self, out_dir: str | Path, selected: list[int] | None = None, keep_fonts: bool = False
    ) -> list[Path]:
        """Write ``<file name>_chapter<n>.epub`` for each selected section.

        ``selected`` holds positions in ``sections``; by default, all chapters.
        """
        if selected is None:
            selected = [i for i, s in enumerate(self.sections) if s.is_chapter]
        name, paths = short_name(self.path.stem), []
        for number, index in enumerate(sorted(selected), 1):
            path = Path(out_dir) / f"{name}_chapter{number}.epub"
            self._write_one(path, self.sections[index], number, keep_fonts)
            paths.append(path)
        return paths

    def _notes_linked_from(self, docs: dict[str, etree._Element]) -> dict[str, etree._Element]:
        names = {p.path: s.title for s in self.sections for p in s.pieces}
        linked = (
            self._resolve(a.get("href"), path)[0]
            for path, root in docs.items() for a in root.iter("{*}a") if a.get("href")
        )
        return {
            path: copy.deepcopy(self._docs[path])
            for path in dict.fromkeys(linked)
            if path in self._docs and path not in docs
            and (_NOTES.search(names.get(path, "")) or _NOTES.search(posixpath.basename(path)))
        }

    def _unlink_missing(self, docs: dict[str, etree._Element]) -> None:
        """Turn links to other chapters into plain text."""
        ids = {
            path: {v for n in root.iter() for v in (n.get("id"), n.get("name")) if v}
            for path, root in docs.items()
        }
        for path, root in docs.items():
            for a in root.iter("{*}a"):
                target, fragment = self._resolve(a.get("href") or "http://x", path)
                if target and (target not in ids or (fragment and fragment not in ids[target])):
                    del a.attrib["href"]

    def _resources(self, docs: dict[str, bytes]) -> list[str]:
        """Images, styles and fonts the documents use, directly or through CSS."""
        found: dict[str, None] = {}

        def add(href: str, base: str) -> None:
            path, _ = self._resolve(href, base)
            if path in self._files and path in self._manifest and path not in found \
                    and self._manifest[path][0] not in _DOCUMENT_TYPES:
                found[path] = None
                if self._manifest[path][0] == "text/css":
                    scan_css(self._files[path].decode("utf-8", "replace"), path)

        def scan_css(css: str, base: str) -> None:
            for m in _CSS_URL.finditer(css):
                add(m[1] or m[2], base)

        for path, data in docs.items():
            for node in _parse(data).iter():
                for name, value in node.attrib.items():
                    if name.rpartition("}")[2] in ("src", "href", "data", "poster"):
                        add(value, path)
            scan_css(data.decode("utf-8"), path)
        if self._cover in self._files:
            found[self._cover] = None
        return list(found)

    def _write_one(self, out_path: Path, section: Section, number: int, keep_fonts: bool) -> None:
        main = {p.path: _extract(self._docs[p.path], p.start, p.end) for p in section.pieces}
        notes = self._notes_linked_from(main)
        trees = {**main, **notes}
        self._unlink_missing(trees)
        docs = {
            path: etree.tostring(root.getroottree(), xml_declaration=True, encoding="utf-8")
            for path, root in trees.items()
        }
        resources = {path: self._files[path] for path in self._resources(docs)}
        if not keep_fonts:
            # Drop the font files and the CSS rules that would point at them.
            docs = {path: _FONT_FACE.sub(b"", data) for path, data in docs.items()}
            resources = {
                path: _FONT_FACE.sub(b"", data) if self._manifest[path][0] == "text/css" else data
                for path, data in resources.items()
                if not path.lower().endswith(_FONT_FILES)
            }

        folder = posixpath.dirname(self._opf_path)

        def href(path: str) -> str:
            return quoteattr(quote(posixpath.relpath(path, folder or ".")))

        title = f"{self.title} – {section.title}"
        identifier = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'{self._identifier}#{number}')}"
        items, cover_meta = [], ""
        for i, path in enumerate([*docs, *resources]):
            kind, properties = self._manifest.get(path, (mimetypes.guess_type(path)[0] or "", ""))
            keep = [p for p in properties.split() if p != "nav"]
            if path == self._cover and self._version == "2.0":
                cover_meta = f'<meta name="cover" content="i{i}"/>'
            extra = f" properties={quoteattr(' '.join(keep))}" if keep and self._version == "3.0" else ""
            items.append(f'<item id="i{i}" href={href(path)} media-type={quoteattr(kind)}{extra}/>')
        spine = [
            f'<itemref idref="i{i}"{"" if path in main else " linear=" + chr(34) + "no" + chr(34)}/>'
            for i, path in enumerate(docs)
        ]
        first = href(next(iter(docs)))
        optional = "".join(
            f"<dc:{tag}>{escape(value)}</dc:{tag}>"
            for tag, value in (("creator", self._author), ("publisher", self._publisher)) if value
        )
        generated = {
            "chapter_toc.ncx": (
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
                f'<head><meta name="dtb:uid" content="{identifier}"/></head>'
                f"<docTitle><text>{escape(title)}</text></docTitle><navMap>"
                f'<navPoint id="n1" playOrder="1"><navLabel><text>{escape(section.title)}</text>'
                f"</navLabel><content src={first}/></navPoint></navMap></ncx>"
            )
        }
        if self._version == "3.0":
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            cover_meta += f'<meta property="dcterms:modified">{now}</meta>'
            items.append(
                '<item id="nav" href="chapter_nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            )
            generated["chapter_nav.xhtml"] = (
                '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                f"<head><title>{escape(title)}</title></head><body>"
                f'<nav epub:type="toc"><ol><li><a href={first}>{escape(section.title)}</a></li></ol></nav>'
                "</body></html>"
            )
        package = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            f'<package xmlns="http://www.idpf.org/2007/opf" version="{self._version}" unique-identifier="id">\n'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:title>{escape(title)}</dc:title><dc:identifier id="id">{identifier}</dc:identifier>'
            f"<dc:language>{escape(self._language)}</dc:language>{optional}{cover_meta}</metadata>\n"
            '<manifest><item id="ncx" href="chapter_toc.ncx" media-type="application/x-dtbncx+xml"/>'
            f'{"".join(items)}</manifest>\n<spine toc="ncx">{"".join(spine)}</spine>\n</package>'
        )
        container = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            f"<rootfile full-path={quoteattr(self._opf_path)} "
            'media-type="application/oebps-package+xml"/></rootfiles></container>'
        )

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            # The format requires "mimetype" to come first and uncompressed.
            zf.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container)
            zf.writestr(self._opf_path, package)
            for name, content in generated.items():
                zf.writestr(posixpath.join(folder, name), content)
            for path, data in docs.items():
                zf.writestr(path, data)
            for path, data in resources.items():
                zf.writestr(path, data)
