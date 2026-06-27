# audiobook-reader

Convert EPUB ebooks into per-chapter **MP3** audiobooks using **Piper**, a fast
offline neural text-to-speech engine. Defaults to the deep Polish voice
`pl_PL-bass-high`, but any Piper voice works.

Everything runs locally — no internet (after the one-time voice download), no API
keys, no quotas.

## How it works

```
EPUB  ──ebooklib/BeautifulSoup──►  chapters (clean text)
                                        │
                                   Piper TTS (offline)
                                        │  streamed PCM
                                     lameenc
                                        │
                              one tagged MP3 per chapter
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Inspect chapter splitting first (no audio generated):
audiobook-reader book.epub --list-chapters

# Generate the audiobook (downloads the bass voice on first run):
audiobook-reader book.epub -o out/

# Use a different voice, bitrate, or slower narration:
audiobook-reader book.epub -o out/ --voice pl_PL-gosia-medium --bitrate 96 --length-scale 1.1
```

Output is one `NN - Chapter title.mp3` per chapter, tagged with the book title
(album), author (artist), and track number so audiobook players keep them in order.

### Options

| Option | Description |
| --- | --- |
| `-o, --output` | Output directory (default: `./<book title>`) |
| `-v, --voice` | Piper voice name to download/use (default: `pl_PL-bass-high`) |
| `-m, --model` | Use a local `.onnx` model instead of downloading |
| `--voices-dir` | Where downloaded voices are cached |
| `-b, --bitrate` | MP3 bitrate in kbps (default: 64) |
| `--length-scale` | Speech rate: `>1.0` slower, `<1.0` faster |
| `--min-chars` | Skip documents shorter than this (default: 200) |
| `--list-chapters` | List detected chapters and exit |

## Polish voices

`pl_PL-bass`, `pl_PL-darkman`, `pl_PL-gosia`, `pl_PL-mc_speech`, `pl_PL-mls_6892`
(append a quality tier, e.g. `-high`, `-medium`). Browse/preview at
<https://rhasspy.github.io/piper-samples/>.
