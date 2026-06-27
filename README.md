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
| `--sentence-pause` | Silence between sentences in seconds (default: 0.3) |
| `--paragraph-pause` | Silence between paragraphs in seconds (default: 0.8) |
| `--cuda` | Run synthesis on an NVIDIA GPU (see below) |
| `--min-chars` | Skip documents shorter than this (default: 200) |
| `--list-chapters` | List detected chapters and exit |

## GPU acceleration (NVIDIA / CUDA)

On CPU, Piper's `high` model runs at roughly 4–5× real-time. On an NVIDIA GPU it's
~3× faster (measured ~15× real-time on an RTX 3050). To enable it, replace the CPU
ONNX Runtime with the GPU build plus the CUDA 12 / cuDNN 9 libraries:

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu==1.22.0" \
    nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 \
    nvidia-cufft-cu12 nvidia-curand-cu12
```

Then add `--cuda`:

```bash
audiobook-reader book.epub -o out/ --cuda
```

Notes:
- Requires an NVIDIA GPU with a recent driver (CUDA 12-capable). On WSL2 the
  Windows driver provides GPU access via `/dev/dxg` — no separate Linux driver.
- `onnxruntime-gpu` **1.22.0** is pinned because it targets CUDA 12 (the 12.x pip
  libraries above install cleanly); newer 1.27 needs CUDA 13.
- The CUDA libraries ship inside the `nvidia-*` pip packages; the app calls
  `onnxruntime.preload_dlls()` so you don't need to set `LD_LIBRARY_PATH`.
- If the GPU can't be used, `--cuda` prints a warning and falls back to CPU.

## Polish voices

`pl_PL-bass`, `pl_PL-darkman`, `pl_PL-gosia`, `pl_PL-mc_speech`, `pl_PL-mls_6892`
(append a quality tier, e.g. `-high`, `-medium`). Browse/preview at
<https://rhasspy.github.io/piper-samples/>.
