"""Run with: .venv/bin/python -m unittest discover tests"""

import tempfile
import unittest
import zipfile
from pathlib import Path

from audiobook_reader.epub_parser import parse_epub
from audiobook_reader.epub_splitter import EpubSplitter, SplitError, short_name

LONG = "Zdanie o niczym szczególnym. " * 12
XHTML = '<html xmlns="http://www.w3.org/1999/xhtml"><head><link rel="stylesheet" href="s%20x.css"/></head><body>{}</body></html>'
CONTAINER = '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="O/b.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'


def make_epub(path, docs, toc, version="2.0", extra=None):
    """``docs``: name -> body; ``toc``: nested [(title, href, children)]."""
    def ncx(entries):
        return "".join(
            f'<navPoint><navLabel><text>{t}</text></navLabel><content src="{h}"/>{ncx(c)}</navPoint>'
            for t, h, c in entries
        )

    def nav(entries):
        return "<ol>" + "".join(
            f'<li><a href="{h}">{t}</a>{nav(c) if c else ""}</li>' for t, h, c in entries
        ) + "</ol>"

    items = "".join(f'<item id="{n}" href="{n}" media-type="application/xhtml+xml"/>' for n in docs)
    files = {
        "META-INF/container.xml": CONTAINER, "O/s x.css": "@font-face { src: url(f.ttf) } p{background:url(img/a.png)}", "O/f.ttf": "FONT",
        "O/img/a.png": "PNG", "O/img/unused.png": "PNG",
        **{f"O/{n}": XHTML.format(b) for n, b in docs.items()},
    }
    items += (
        '<item id="f" href="f.ttf" media-type="application/x-font-ttf"/>'
        '<item id="css" href="s%20x.css" media-type="text/css"/><item id="a" href="img/a.png" '
        'media-type="image/png"/><item id="u" href="img/unused.png" media-type="image/png"/>'
    )
    if toc and version == "2.0":
        files["O/t.ncx"] = f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>{ncx(toc)}</navMap></ncx>'
        items += '<item id="t" href="t.ncx" media-type="application/x-dtbncx+xml"/>'
    elif toc:
        files["O/nav.xhtml"] = (
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f'<body><nav epub:type="toc">{nav(toc)}</nav></body></html>'
        )
        items += '<item id="t" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
    files["O/b.opf"] = (
        f'<package xmlns="http://www.idpf.org/2007/opf" version="{version}">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>A &amp; B</dc:title>'
        f"<dc:creator>Autor</dc:creator></metadata><manifest>{items}</manifest><spine>"
        + "".join(f'<itemref idref="{n}"/>' for n in docs) + "</spine></package>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in {**files, **(extra or {})}.items():
            zf.writestr(name, content)


class SplitterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.book = self.dir / "Moja książka.epub"

    def split(self, *args, **kwargs):
        make_epub(self.book, *args, **kwargs)
        splitter = EpubSplitter(self.book)
        return splitter, splitter.write(self.dir)

    def texts(self, paths):
        return ["\n".join(c.text for c in parse_epub(str(p), min_chars=0).chapters) for p in paths]

    def test_several_chapters_in_one_file(self):
        body = (
            f'<div class="w"><h2><a id="a"/>Jeden</h2><p>ALFA&nbsp;1 {LONG}</p></div>'
            f'<div class="w"><p>KONIEC1</p><h2>Dwa<a id="b"/></h2><p>BETA {LONG}</p></div>'
        )
        for version in ("2.0", "3.0"):
            with self.subTest(version):
                toc = [("Jeden", "x.xhtml#a", []), ("Dwa", "x.xhtml#b", [])]
                _, paths = self.split({"x.xhtml": body}, toc, version)
                self.assertEqual(
                    ["Moja książka_chapter1.epub", "Moja książka_chapter2.epub"], [p.name for p in paths]
                )
                one, two = self.texts(paths)
                self.assertTrue(one.startswith("Jeden\n\nALFA 1") and one.endswith("KONIEC1"), one)
                self.assertTrue(two.startswith("Dwa\n\nBETA") and "ALFA" not in two, two)
                self.assertEqual("A & B – Dwa", parse_epub(str(paths[1])).title)

    def test_chapter_spanning_files_parts_and_front_matter(self):
        docs = {
            "cover.xhtml": "<p>Okładka</p>", "p1.xhtml": "<h1>Część I</h1>",
            "c1.xhtml": f"<p>C1a {LONG}</p>", "c1b.xhtml": f"<p>C1b {LONG}</p>",
            "c2.xhtml": f"<p>C2 {LONG}</p>",
        }
        toc = [
            ("Okładka", "cover.xhtml", []),
            ("Część I", "p1.xhtml", [("Rozdział 1", "c1.xhtml", [("Podrozdział", "c1b.xhtml", [])])]),
            ("Rozdział 2", "c2.xhtml", []),
        ]
        splitter, paths = self.split(docs, toc)
        self.assertEqual(["Okładka", "Część I", "Rozdział 1", "Podrozdział", "Rozdział 2"][:3],
                         [s.title for s in splitter.sections][:3])
        everything = " ".join(self.texts(paths))
        for marker in ("C1a", "C1b", "C2"):
            self.assertEqual(1, everything.count(marker))
        self.assertNotIn("Okładka", everything)

    def test_footnotes_links_and_resources(self):
        docs = {
            "c1.xhtml": f'<p id="r1">C1 <a href="notes.xhtml#n1">1</a> <a href="c2.xhtml">dalej</a> {LONG}</p>',
            "c2.xhtml": f"<p>C2 {LONG}</p>",
            "notes.xhtml": f'<p id="n1"><a href="c1.xhtml#r1">1</a> NOTKA {LONG}</p>',
        }
        toc = [("I", "c1.xhtml", []), ("II", "c2.xhtml", []), ("Przypisy", "notes.xhtml", [])]
        _, paths = self.split(docs, toc)
        with zipfile.ZipFile(paths[0]) as zf:
            names, chapter = zf.namelist(), zf.read("O/c1.xhtml").decode()
            self.assertEqual("mimetype", names[0])
            self.assertIn("notes.xhtml#n1", chapter)
            self.assertNotIn("c2.xhtml", chapter)
            self.assertIn("dalej", chapter)
            self.assertIn("O/notes.xhtml", names)
            self.assertIn("O/s x.css", names)
            self.assertIn("O/img/a.png", names)
            self.assertNotIn("O/img/unused.png", names)
        self.assertNotIn("O/notes.xhtml", zipfile.ZipFile(paths[1]).namelist())
        # Notes stay reachable by link, but the narrator doesn't read them as a chapter.
        self.assertNotIn("NOTKA", self.texts(paths)[0])

    def test_fonts_are_optional(self):
        splitter, paths = self.split({"c1.xhtml": f"<p>C1 {LONG}</p>"}, [("I", "c1.xhtml", [])])
        for keep in (False, True):
            with self.subTest(keep), zipfile.ZipFile(splitter.write(self.dir, keep_fonts=keep)[0]) as zf:
                self.assertEqual(keep, "O/f.ttf" in zf.namelist())
                self.assertEqual(keep, b"f.ttf" in zf.read("O/b.opf"))
                self.assertEqual(keep, b"@font-face" in zf.read("O/s x.css"))
                self.assertIn(b"p{background", zf.read("O/s x.css"))

    def test_long_names_are_shortened(self):
        for name, expected in {
            "Król (tom 1)": "Król (tom 1)",
            "Waldkauz (Szczepan Twardoch) (z-library.sk, 1lib.sk, z-lib.sk)": "Waldkauz",
            "Król -- Szczepan Twardoch -- Król 1, 2016 -- WYDAWNICTWO LITERACKIE": "Król",
            "Psychologia pieniędzy. Ponadczasowe lekcje o bogactwie, chciwości (Morgan Housel)":
                "Psychologia pieniędzy. Ponadczasowe lekcje o",
            "x" * 200: "x" * 50,
            "(" + "y" * 80 + ")": "(" + "y" * 49,
        }.items():
            with self.subTest(name):
                self.assertEqual(expected, short_name(name))

    def test_whole_file_as_one_chapter(self):
        docs = {"t.xhtml": "<h1>Rozdział 3</h1>", "a.xhtml": f"<p>C1 {LONG}</p>", "b.xhtml": f"<p>C2 {LONG}</p>"}
        make_epub(self.book, docs, [])
        self.assertEqual(2, len(parse_epub(str(self.book)).chapters))
        (only,) = parse_epub(str(self.book), split_chapters=False).chapters
        self.assertTrue(only.text.startswith("Rozdział 3\n\nC1") and "C2" in only.text)

    def test_without_table_of_contents(self):
        docs = {"a.xhtml": "<p>krótko</p>", "b.xhtml": f"<h1>Pierwszy</h1><p>{LONG}</p>", "c.xhtml": f"<p>{LONG}</p>"}
        splitter, paths = self.split(docs, [])
        self.assertEqual(2, len(paths))
        self.assertEqual("Pierwszy", splitter.sections[1].title)

    def test_unusable_files(self):
        self.book.write_text("not a zip")
        with self.assertRaises(SplitError):
            EpubSplitter(self.book)
        drm = '<encryption><CipherReference URI="O/a.xhtml"/></encryption>'
        make_epub(self.book, {"a.xhtml": LONG}, [], extra={"META-INF/encryption.xml": drm})
        with self.assertRaisesRegex(SplitError, "DRM"):
            EpubSplitter(self.book)


if __name__ == "__main__":
    unittest.main()
