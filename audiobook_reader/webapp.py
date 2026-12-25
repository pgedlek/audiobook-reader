"""A small Gradio frontend: turn an EPUB into MP3 chapters, or split it into EPUBs.

Run with ``audiobook-reader-web`` (or ``python -m audiobook_reader.webapp``).
The heavy lifting is delegated to the same pipeline the CLI uses, so the web UI
is just a thin layer of file upload, option controls and progress reporting.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import gradio as gr

from . import omnivoice
from .epub_parser import parse_epub
from .epub_splitter import EpubSplitter, SplitError, short_name
from .pipeline import build_audiobook
from .tts import DEFAULT_VOICE, PiperTTS, ensure_voice

DEFAULT_VOICES_DIR = Path.home() / ".local" / "share" / "piper-voices"

PIPER = "Piper (fast)"
OMNIVOICE = "OmniVoice (clearest, slow)"
OMNIVOICE_FAST = "OmniVoice fast (may slur a word)"

# A few known Polish voices; the field allows typing any other Piper voice name.
POLISH_VOICES = [
    "pl_PL-bass-high",
    "pl_PL-darkman-medium",
    "pl_PL-gosia-medium",
    "pl_PL-mc_speech-medium",
    "pl_PL-mls_6892-low",
]


def _zip_chapters(files: list[Path], book_title: str, out_dir: Path) -> Path:
    """Bundle the chapter files into a single zip for one-click download."""
    safe = "".join(c for c in book_title if c.isalnum() or c in " -_")[:60].strip()
    zip_path = out_dir / f"{safe or 'audiobook'}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    return zip_path


def generate(
    epub_file,
    split_chapters: bool,
    engine: str,
    voice: str,
    use_cuda: bool,
    bitrate: int,
    length_scale: float,
    sentence_pause: float,
    paragraph_pause: float,
    min_chars: int,
    progress=gr.Progress(),
):
    """Gradio handler: yields status updates, then the final downloads."""
    if epub_file is None:
        raise gr.Error("Please upload an EPUB file first.")

    epub_path = Path(epub_file)
    progress(0.0, desc="Reading EPUB...")
    book = parse_epub(str(epub_path), int(min_chars), split_chapters)
    if not book.chapters:
        raise gr.Error(
            "No chapters found. Try lowering 'Minimum characters per chapter'."
        )

    total = len(book.chapters)
    status = [f'**{book.title}** — {book.author}', f"{total} chapter(s) detected." if split_chapters else "Converting the whole file into one MP3.", ""]
    yield "\n\n".join(status), None, None

    if engine != PIPER:
        progress(0.02, desc="Loading OmniVoice...")
        try:
            tts = omnivoice.OmniVoiceTTS(float(length_scale), fast=engine == OMNIVOICE_FAST)
        except RuntimeError as exc:
            raise gr.Error(str(exc))
        backend = "OmniVoice on GPU"
    else:
        # Resolve (downloading if needed) and load the voice.
        progress(0.02, desc=f"Loading voice '{voice}'...")
        model_path = ensure_voice(voice, DEFAULT_VOICES_DIR)
        tts = PiperTTS(model_path, length_scale=float(length_scale), use_cuda=bool(use_cuda))
        backend = "Piper on GPU (CUDA)" if tts.using_cuda else "Piper on CPU"
    if engine == PIPER and use_cuda and not tts.using_cuda:
        backend = (
            "CPU — ⚠️ CUDA requested but unavailable; fell back. "
            "Fix by running `bash scripts/enable-gpu.sh`."
        )
    status.append(f"Backend: **{backend}**")
    yield "\n\n".join(status), None, None

    # Render to a fresh temp directory so concurrent/old jobs don't collide.
    out_dir = Path(tempfile.mkdtemp(prefix="audiobook_"))
    produced: list[Path] = []

    def render_status() -> str:
        done = [f"- [{i}/{total}] {p.name}" for i, p in enumerate(produced, 1)]
        return "\n".join(["\n\n".join(status), "", *done])

    def show_progress(chapter: int, _total: int, fraction: float) -> None:
        progress((chapter - 1 + fraction) / total, desc=f"Chapter {chapter}/{total}: {fraction:.0%}")

    try:
        for result in build_audiobook(
            epub_path,
            out_dir,
            tts,
            bitrate=int(bitrate),
            min_chars=int(min_chars),
            split_chapters=split_chapters,
            sentence_pause=float(sentence_pause),
            paragraph_pause=float(paragraph_pause),
            on_progress=show_progress,
        ):
            produced.append(result.path)
            yield render_status(), None, None
    finally:
        tts.close()

    status.append(f"**Done — {len(produced)} file(s).**")
    # Preview the first chapter; offer the whole book as a zip, or a lone MP3 as it is.
    result = _zip_chapters(produced, book.title, out_dir) if split_chapters else produced[0]
    yield render_status(), str(produced[0]), str(result)


def list_sections(epub_file):
    """Gradio handler: show what's in the uploaded book, with chapters ticked."""
    if epub_file is None:
        return gr.CheckboxGroup(choices=[], value=[], visible=False), "", None
    try:
        splitter = EpubSplitter(epub_file)
    except SplitError as exc:
        raise gr.Error(str(exc))
    choices = [
        (f"{s.title} ({s.char_count:,} characters)", i) for i, s in enumerate(splitter.sections)
    ]
    chapters = [i for i, s in enumerate(splitter.sections) if s.is_chapter]
    status = f"**{splitter.title}**: {len(chapters)} chapter(s) found."
    return gr.CheckboxGroup(choices=choices, value=chapters, visible=True), status, None


def split(epub_file, selected: list[int], keep_fonts: bool = False):
    """Gradio handler: write one EPUB per ticked section and zip them."""
    if epub_file is None:
        raise gr.Error("Please upload an EPUB file first.")
    if not selected:
        raise gr.Error("Tick at least one chapter.")
    out_dir = Path(tempfile.mkdtemp(prefix="epub_split_"))
    try:
        files = EpubSplitter(epub_file).write(out_dir, selected, keep_fonts)
    except SplitError as exc:
        raise gr.Error(str(exc))
    zip_path = _zip_chapters(files, f"{short_name(Path(epub_file).stem)}_chapters", out_dir)
    status = "\n".join([f"**Done: {len(files)} file(s).**", "", *(f"- {f.name}" for f in files)])
    return status, str(zip_path)


def _audiobook_tab() -> None:
    with gr.Row():
        with gr.Column(scale=1):
            epub_in = gr.File(label="EPUB file", file_types=[".epub"], type="filepath")
            split_chapters = gr.Checkbox(
                value=True, label="Split into chapters",
                info="Makes one MP3 per chapter. Untick for a file that is already a single "
                "chapter, such as one from the Split EPUB tab: you get one MP3.",
            )
            engine = gr.Radio(
                [PIPER, OMNIVOICE, OMNIVOICE_FAST],
                value=OMNIVOICE if omnivoice.is_installed() else PIPER,
                label="Narrator",
                info="OmniVoice always uses the GPU and its own deep voice.",
            )
            voice = gr.Dropdown(
                POLISH_VOICES, value=DEFAULT_VOICE, label="Piper voice",
                allow_custom_value=True,
                info="Any Piper voice name; downloaded on first use.",
            )
            use_cuda = gr.Checkbox(value=False, label="Run Piper on the GPU (CUDA)")
            with gr.Accordion("Audio options", open=False):
                bitrate = gr.Slider(32, 192, value=64, step=16, label="MP3 bitrate (kbps)")
                length_scale = gr.Slider(
                    0.7, 1.6, value=1.0, step=0.05, label="Speech rate (>1 slower)"
                )
                sentence_pause = gr.Slider(
                    0.0, 1.5, value=0.2, step=0.05, label="Pause between sentences (s)"
                )
                paragraph_pause = gr.Slider(
                    0.0, 2.5, value=0.5, step=0.1, label="Pause between paragraphs (s)"
                )
                min_chars = gr.Slider(
                    0, 1000, value=200, step=50, label="Min characters per chapter"
                )
            run = gr.Button("Generate audiobook", variant="primary")
        with gr.Column(scale=1):
            status = gr.Markdown(label="Status")
            preview = gr.Audio(label="Preview (first chapter)", type="filepath")
            download = gr.File(label="Download (.zip, or .mp3 if not split)")

    run.click(
        fn=generate,
        inputs=[epub_in, split_chapters, engine, voice, use_cuda, bitrate, length_scale,
                sentence_pause, paragraph_pause, min_chars],
        outputs=[status, preview, download],
    )


def _split_tab() -> None:
    with gr.Row():
        with gr.Column(scale=1):
            epub_in = gr.File(label="EPUB file", file_types=[".epub"], type="filepath")
            sections = gr.CheckboxGroup(
                label="Chapters to save", visible=False,
                info="Each ticked item becomes its own EPUB, numbered from 1.",
            )
            keep_fonts = gr.Checkbox(
                value=False, label="Keep original fonts",
                info="Copies the fonts into every chapter, so files get much bigger. "
                "Not needed for audiobooks.",
            )
            run = gr.Button("Split into chapters", variant="primary")
        with gr.Column(scale=1):
            status = gr.Markdown(label="Status")
            download = gr.File(label="Download all chapters (.zip)")

    epub_in.change(fn=list_sections, inputs=epub_in, outputs=[sections, status, download])
    run.click(fn=split, inputs=[epub_in, sections, keep_fonts], outputs=[status, download])


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Audiobook Reader") as demo:
        gr.Markdown(
            "# 📖 Audiobook Reader\n"
            "Turn an EPUB into a per-chapter MP3 audiobook with offline Polish "
            "text-to-speech, or split it into one EPUB per chapter."
        )
        with gr.Tab("Audiobook"):
            _audiobook_tab()
        with gr.Tab("Split EPUB"):
            _split_tab()
    # One synthesis job at a time (single GPU / CPU-bound workload).
    demo.queue(default_concurrency_limit=1)
    return demo


def main() -> None:
    build_interface().launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
