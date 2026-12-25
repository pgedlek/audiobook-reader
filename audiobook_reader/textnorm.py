"""Spell out Polish numbers, dates, times and abbreviations before synthesis.

Speech models guess badly at raw digits ("1937" came out as "1033") and read
"godz." literally. Polish needs the right grammatical form, so years, dates and
hours become inflected ordinals: "w 1937 r." -> "w tysiąc dziewięćset
trzydziestym siódmym roku". Where the case can't be known from nearby words we
fall back to the plain form ("Nalewki 26" -> "Nalewki dwadzieścia sześć").
"""

from __future__ import annotations

import re

_UNITS = (
    "zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć jedenaście "
    "dwanaście trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście "
    "dziewiętnaście"
).split()
_TENS = (
    "- - dwadzieścia trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt "
    "siedemdziesiąt osiemdziesiąt dziewięćdziesiąt"
).split()
_HUNDREDS = "- sto dwieście trzysta czterysta pięćset sześćset siedemset osiemset dziewięćset".split()

# Ordinals, masculine nominative.
_UNITS_ORD = (
    "zerowy pierwszy drugi trzeci czwarty piąty szósty siódmy ósmy dziewiąty dziesiąty "
    "jedenasty dwunasty trzynasty czternasty piętnasty szesnasty siedemnasty osiemnasty "
    "dziewiętnasty"
).split()
_TENS_ORD = (
    "- - dwudziesty trzydziesty czterdziesty pięćdziesiąty sześćdziesiąty "
    "siedemdziesiąty osiemdziesiąty dziewięćdziesiąty"
).split()
_HUNDREDS_ORD = (
    "- setny dwusetny trzechsetny czterechsetny pięćsetny sześćsetny siedemsetny "
    "osiemsetny dziewięćsetny"
).split()

_GEN, _LOC, _FEM = "ego", "ym", "ej"  # endings: -ego, -ym, feminine -ej

_MONTHS = (
    "stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|"
    "października|listopada|grudnia"
)
# (one, two-to-four, many)
_COUNTED = {
    "zł": ("złoty", "złote", "złotych"),
    "gr": ("grosz", "grosze", "groszy"),
    "km": ("kilometr", "kilometry", "kilometrów"),
    "cm": ("centymetr", "centymetry", "centymetrów"),
    "mm": ("milimetr", "milimetry", "milimetrów"),
    "kg": ("kilogram", "kilogramy", "kilogramów"),
    "%": ("procent", "procent", "procent"),
}


def _plural(n: int, forms: tuple[str, str, str]) -> str:
    if n == 1:
        return forms[0]
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return forms[1]
    return forms[2]


def cardinal(n: int) -> str:
    """26 -> "dwadzieścia sześć"."""
    if n == 0:
        return _UNITS[0]
    words: list[str] = []
    for size, forms in (
        (1_000_000, ("milion", "miliony", "milionów")),
        (1_000, ("tysiąc", "tysiące", "tysięcy")),
    ):
        count, n = divmod(n, size)
        if count:
            if count > 1:
                words.append(cardinal(count))
            words.append(_plural(count, forms))
    if n >= 100:
        words.append(_HUNDREDS[n // 100])
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10])
        n %= 10
    if n:
        words.append(_UNITS[n])
    return " ".join(words)


def _inflect(word: str, ending: str) -> str:
    if not ending:
        return word
    if word.endswith("y"):
        return word[:-1] + ending
    # drugi, trzeci: soft stems take -iego / -im / -iej.
    return word + {_GEN: "ego", _LOC: "m", _FEM: "ej"}[ending]


def ordinal(n: int, ending: str = "") -> str:
    """1937 -> "tysiąc dziewięćset trzydziesty siódmy", optionally inflected."""
    if n == 2000:
        return _inflect("dwutysięczny", ending)
    if n == 1000:
        return _inflect("tysięczny", ending)
    rest = n % 100
    if rest == 0 and n % 1000:
        head, tail = n - n % 1000, [_HUNDREDS_ORD[n % 1000 // 100]]
    elif rest < 20:
        head, tail = n - rest, [_UNITS_ORD[rest]]
    else:
        head, tail = n - rest, [_TENS_ORD[rest // 10]]
        if rest % 10:
            tail.append(_UNITS_ORD[rest % 10])
    words = [cardinal(head)] if head else []
    return " ".join(words + [_inflect(w, ending) for w in tail])


def _number(text: str) -> str:
    """Plain reading; long codes and numbers with leading zeros go digit by digit."""
    if len(text) > 7 or (len(text) > 1 and text[0] == "0"):
        return " ".join(_UNITS[int(d)] for d in text)
    return cardinal(int(text))


_LOC_PREPOSITIONS = {"w", "we", "po", "o", "przy"}
_GEN_PREPOSITIONS = {"od", "do", "z", "ze", "około", "koło"}
_YEAR = r"(1\d{3}|20\d{2})"


def _year_word(m: re.Match) -> str:
    """"w 1933 roku", "9 lipca 1937 r.", "rok 1937", "przed 1930 rokiem"."""
    before, year, after = m.group("before") or "", int(m.group("year")), m.group("after")
    if after == "rok":
        ending = ""
    elif after == "rokiem" or before.strip().lower() in _LOC_PREPOSITIONS:
        ending = _LOC
    else:
        ending = _GEN
    noun = "roku" if after == "r." else after
    if after == "r." and re.match(r"\s*($|[A-ZĄĆĘŁŃÓŚŹŻ–—])", m.string[m.end():]):
        noun += "."  # that full stop also ended the sentence
    return f"{before}{ordinal(year, ending)} {noun}"


def _year_after_noun(m: re.Match) -> str:
    before, noun, year = m.group(1) or "", m.group(2), int(m.group(3))
    if noun.lower() == "rok":
        ending = ""
    elif noun.lower() == "rokiem" or before.strip().lower() in _LOC_PREPOSITIONS:
        ending = _LOC
    else:
        ending = _GEN
    return f"{before}{noun} {ordinal(year, ending)}"


def _bare_year(m: re.Match) -> str:
    ending = _LOC if m.group(1).lower() in _LOC_PREPOSITIONS else _GEN
    return f"{m.group(1)} {ordinal(int(m.group(2)), ending)}"


def _time(m: re.Match) -> str:
    hour, minutes = int(m.group("h")), m.group("m")
    if hour > 24 or (minutes and int(minutes) > 59):
        return m.group(0)
    prefix = m.group("o") or ""
    noun = ""
    if m.group("g"):
        noun = "godzina " if not prefix and m.group("g").startswith("godz.") else "godzinie "
        if m.group("g") in ("godzina", "godziny", "godzinę", "godzinie"):
            noun = m.group("g") + " "
    ending = _FEM if noun != "godzina " else ""
    spoken = ordinal(hour, ending) if hour else "zerowej"
    if not ending:
        spoken = re.sub(r"(?<=c)i$", "ia", spoken)  # trzecia
        spoken = re.sub(r"[yi]$", "a", spoken)
    if minutes and int(minutes):
        spoken += " " + ("zero " if minutes[0] == "0" else "") + cardinal(int(minutes))
    return f"{prefix}{noun}{spoken}"


_ABBREVIATIONS = [
    (r"\b((?:przy|na|z|do|od|w)\s+)ul\.", r"\1ulicy"),
    (r"\bul\.", "ulica"),
    (r"\bdr\b\.?(?=\s)", "doktor"),
    (r"\bprof\.", "profesor"),
    (r"\bnr\b\.?", "numer"),
    (r"\bnp\.", "na przykład"),
    (r"\bm\.\s?in\.", "między innymi"),
    (r"\btzn\.", "to znaczy"),
    (r"\bitd\b", "i tak dalej"),
    (r"\bitp\b", "i tym podobne"),
]


def normalize(text: str) -> str:
    """Return ``text`` with digits and common abbreviations written as words."""
    text = re.sub(r"\s?\[\d+\]", "", text)  # footnote markers
    for pattern, replacement in _ABBREVIATIONS:
        text = re.sub(pattern, replacement, text)

    # Times: "o godz. 18.30", "o godzinie 8", "o 18:30".
    text = re.sub(
        r"\b(?P<o>[Oo]\s+|[Oo]koło\s+|[Pp]o\s+)?(?P<g>godz\.|godzin(?:a|y|ę|ie))\s*"
        r"(?P<h>\d{1,2})(?:[.:](?P<m>\d{2}))?(?!\d)",
        _time, text,
    )
    text = re.sub(r"\b(?P<g>)(?P<o>[Oo]\s+)(?P<h>\d{1,2})[.:](?P<m>\d{2})(?!\d)", _time, text)

    # Dates and years.
    text = re.sub(
        rf"\b(\d{{1,2}})\s+({_MONTHS})\b",
        lambda m: f"{ordinal(int(m[1]), _GEN)} {m[2]}" if 1 <= int(m[1]) <= 31 else m[0],
        text,
    )
    text = re.sub(
        r"(?P<before>\b[^\W\d_]+\s+)?\b(?P<year>[1-9]\d{3})\s+(?P<after>rokiem|roku|rok\b|r\.)",
        _year_word, text,
    )
    text = re.sub(rf"(\b[^\W\d_]+\s+)?\b([Rr]ok(?:u|iem)?)\s+{_YEAR}(?!\d|,\d|[/–-])", _year_after_noun, text)
    text = re.sub(rf"\b([Ww]e?|[Pp]o|[Oo]d|[Dd]o|[Zz]e?|[Oo]koło)\s+{_YEAR}(?!\d|,\d|[/–-])", _bare_year, text)

    # Quantities with units.
    text = re.sub(
        r"(?<![\d,.])(\d{1,7})\s?(zł|gr|km|cm|mm|kg|%)(?!\w)",
        lambda m: f"{cardinal(int(m[1]))} {_plural(int(m[1]), _COUNTED[m[2]])}",
        text,
    )
    # Ranges, decimals, thousands written with spaces, then whatever is left.
    text = re.sub(r"(?<=\d)\s?–\s?(?=\d)", " do ", text)
    text = re.sub(r"\b(\d{1,3})((?:[ \u00a0]\d{3})+)\b(?![ \u00a0-]\d)",
                  lambda m: m[1] + re.sub(r"\D", "", m[2]), text)
    text = re.sub(r"(\d+),(\d+)", lambda m: f"{_number(m[1])} przecinek {_number(m[2])}", text)
    text = re.sub(r"(?<!\S)\.(?=\d)", "", text)  # calibre ".45"
    text = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", text)  # "170H"
    text = re.sub(r"\d+", lambda m: _number(m[0]), text)
    return text
