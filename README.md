# audiobook-reader

Convert Polish EPUB ebooks into per-chapter **MP3** audiobooks, with a choice of
two offline text-to-speech engines:

- **Piper** (default): fast, runs on CPU or GPU, any Piper voice.
- **OmniVoice**: a deep male narrator with far fewer mispronounced words, but much
  slower. Needs an NVIDIA GPU. See [OmniVoice](#omnivoice-clearest-narrator).

Everything runs locally — no internet (after the one-time voice download), no API
keys, no quotas.

## How it works

```
EPUB  ──ebooklib/BeautifulSoup──►  chapters (clean text)
                                        │
                       numbers and abbreviations → words
                                        │
                              Piper or OmniVoice (offline)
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
| `-e, --engine` | `piper` (default) or `omnivoice` |
| `--fast` | OmniVoice only: nearly twice as fast, may slur an occasional word |
| `-v, --voice` | Piper voice name to download/use (default: `pl_PL-bass-high`) |
| `-m, --model` | Use a local `.onnx` model instead of downloading |
| `--voices-dir` | Where downloaded voices are cached |
| `-b, --bitrate` | MP3 bitrate in kbps (default: 64) |
| `--length-scale` | Speech rate: `>1.0` slower, `<1.0` faster |
| `--sentence-pause` | Silence between sentences in seconds (default: 0.3) |
| `--paragraph-pause` | Silence between paragraphs in seconds (default: 0.8) |
| `--cuda` | Run synthesis on an NVIDIA GPU (see below) |
| `--no-split` | Make one MP3 from the whole file, e.g. an EPUB that is already one chapter |
| `--min-chars` | Skip documents shorter than this (default: 200) |
| `--list-chapters` | List detected chapters and exit |

## OmniVoice (clearest narrator)

```bash
bash scripts/setup-omnivoice.sh                      # once, ~11 GB
audiobook-reader book.epub -o out/ --engine omnivoice
audiobook-reader book.epub -o out/ --engine omnivoice --fast
```

Measured on an RTX 3050 laptop GPU (100,000 characters is roughly 2.5 hours of audio):

| | Time per 100,000 characters |
| --- | --- |
| Piper on GPU | ~10 min |
| OmniVoice `--fast` | ~35 min |
| OmniVoice | ~70 min |

It is installed in its own virtualenv under `~/.local/share/audiobook-reader`, so
it can't disturb Piper's CUDA setup. The narrator imitates the recording in
`audiobook_reader/assets/`, made with Piper's `bass` voice. The model weights are
licensed CC-BY-NC: personal, non-commercial use only.

## Web UI

A small [Gradio](https://gradio.app) frontend lets you upload an EPUB, pick the
voice/speed/pauses, optionally enable CUDA, watch per-chapter progress, preview
the first chapter, and download all chapters as a zip. Untick **Split into chapters**
to turn a file that is already a single chapter into one MP3.

```bash
pip install -e ".[web]"     # installs gradio
audiobook-reader-web        # serves on http://127.0.0.1:7860
```

Then open <http://localhost:7860> in your browser (on WSL2, Windows forwards
`localhost` into WSL automatically). Synthesis jobs run one at a time.

### Splitting an EPUB into chapters

The **Split EPUB** tab turns `title.epub` into a zip with `title_chapter1.epub`,
`title_chapter2.epub` and so on. Chapters come from the book's table of contents;
covers, footnotes and similar pages start unticked. Linked footnotes are copied
into each chapter that uses them. Fonts are left out to keep the files small, unless
**Keep original fonts** is ticked. Copy-protected (DRM) books can't be split.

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

> **Gotcha:** `piper-tts` depends on the CPU `onnxruntime` package, so running
> any `pip install` (including `pip install -e .`) can reinstall the CPU build on
> top of `onnxruntime-gpu` and silently disable CUDA. If CUDA stops working
> ("CUDAExecutionProvider is not in available providers"), re-enable it with:
>
> ```bash
> bash scripts/enable-gpu.sh
> ```

## Polish voices

`pl_PL-bass`, `pl_PL-darkman`, `pl_PL-gosia`, `pl_PL-mc_speech`, `pl_PL-mls_6892`
(append a quality tier, e.g. `-high`, `-medium`). Browse/preview at
<https://rhasspy.github.io/piper-samples/>.
