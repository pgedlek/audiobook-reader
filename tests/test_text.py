"""Run with: .venv/bin/python -m unittest discover tests"""

import unittest

from audiobook_reader.epub_parser import _clean_text
from audiobook_reader.omnivoice import _group_sentences
from audiobook_reader.textnorm import cardinal, normalize, ordinal
from audiobook_reader.tts import PcmChunk, SpeechEngine


class NormalizeTest(unittest.TestCase):
    CASES = {
        # dates and years
        "9 lipca 1937 roku w Warszawie": "dziewiątego lipca tysiąc dziewięćset trzydziestego siódmego roku w Warszawie",
        "Do 1930 roku ulica": "Do tysiąc dziewięćset trzydziestego roku ulica",
        "zbankrutował w 1933 roku.": "zbankrutował w tysiąc dziewięćset trzydziestym trzecim roku.",
        "We wrześniu 1939 roku": "We wrześniu tysiąc dziewięćset trzydziestego dziewiątego roku",
        "że w roku 1920, i": "że w roku tysiąc dziewięćset dwudziestym, i",
        "rok 1937 był": "rok tysiąc dziewięćset trzydziesty siódmy był",
        "od 1913 w Warszawie": "od tysiąc dziewięćset trzynastego w Warszawie",
        "W 1910 wyjechał": "W tysiąc dziewięćset dziesiątym wyjechał",
        "w 1900 roku": "w tysiąc dziewięćsetnym roku",
        "w 2000 r. Potem": "w dwutysięcznym roku. Potem",
        "w 2014 r. w domu": "w dwa tysiące czternastym roku w domu",
        "w latach 1864–1919": "w latach tysiąc osiemset sześćdziesiąt cztery do tysiąc dziewięćset dziewiętnaście",
        # times
        "o godz. 18.30 dr Szapiro": "o godzinie osiemnastej trzydzieści doktor Szapiro",
        "o godzinie 8": "o godzinie ósmej",
        "o 7:05 rano": "o siódmej zero pięć rano",
        "godz. 3": "godzina trzecia",
        "godz. 2": "godzina druga",
        # amounts
        "zapłacił 250 zł": "zapłacił dwieście pięćdziesiąt złotych",
        "22 zł i 12 gr": "dwadzieścia dwa złote i dwanaście groszy",
        "1% podatku": "jeden procent podatku",
        "około 1 500 000 ludzi": "około milion pięćset tysięcy ludzi",
        # addresses, models, calibres
        "przy ul. Nalewki 26, nr 6": "przy ulicy Nalewki dwadzieścia sześć, numer sześć",
        "kula kalibru 7,63 z": "kula kalibru siedem przecinek sześćdziesiąt trzy z",
        "amunicję .45, grubszą": "amunicję czterdzieści pięć, grubszą",
        "mercedesie 170H": "mercedesie sto siedemdziesiąt H",
        "Lockheed L-10 Electra": "Lockheed L-dziesięć Electra",
        "KRS 0000070056": "KRS zero zero zero zero zero siedem zero zero pięć sześć",
        # untouched or removed
        "Bez cyfr, bez zmian.": "Bez cyfr, bez zmian.",
        "przypis[12] tutaj": "przypis tutaj",
    }

    def test_cases(self):
        for source, expected in self.CASES.items():
            with self.subTest(source):
                self.assertEqual(expected, normalize(source))

    def test_number_words(self):
        self.assertEqual("dwanaście tysięcy trzysta czterdzieści pięć", cardinal(12345))
        self.assertEqual("dwudziesty pierwszy", ordinal(21))


class ParagraphTest(unittest.TestCase):
    def test_paragraphs_inline_markup_and_hidden_characters(self):
        html = (
            "<html><body><!-- hidden --><h1>Ty\u00adtuł</h1><p><span>N</span>ie ma\n go<br/>tu.</p>"
            "<div><p>Dru&shy;gi <em>akapit</em>.</p></div></body></html>"
        ).encode()
        self.assertEqual(("Tytuł", "Tytuł\n\nNie ma go\ntu.\n\nDrugi akapit."), _clean_text(html))

    def test_pauses_and_progress(self):
        class Fake(SpeechEngine):
            def synthesize(self, text):
                for _ in text.split(". "):
                    yield PcmChunk(b"xx", 1000, 1)

        seen = []
        chunks = Fake().synthesize_with_pauses("A. B\n\n* * *\n\nC", 0.1, 0.5, seen.append)
        self.assertEqual([2, 200, 2, 1000, 2], [len(c.pcm) for c in chunks])
        self.assertEqual(1.0, seen[-1])

    def test_grouping_keeps_all_text(self):
        text = " ".join(f"Zdanie numer {i} jest tutaj." for i in range(40))
        pieces = list(_group_sentences(text))
        self.assertEqual(text, " ".join(pieces))
        self.assertLessEqual(max(map(len, pieces)), 240)


if __name__ == "__main__":
    unittest.main()
