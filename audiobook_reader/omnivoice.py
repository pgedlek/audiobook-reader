"""OmniVoice engine: slower than Piper, but far fewer mispronounced words.

The narrator imitates a short recording (``assets/bass.wav``, Piper's bass
voice). The model runs in a separate process with its own virtualenv; see
``scripts/setup-omnivoice.sh`` for why.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

from .tts import PcmChunk, SpeechEngine

HOME = Path(
    os.environ.get("AUDIOBOOK_OMNIVOICE_DIR")
    or Path.home() / ".local" / "share" / "audiobook-reader" / "omnivoice"
)
_ASSETS = Path(__file__).parent / "assets"

STEPS = 32       # refinement passes per chunk
FAST_STEPS = 16  # about twice as fast, occasionally slurs a word

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_MAX_CHARS = 240


def is_installed() -> bool:
    return (HOME / "venv/bin/python").exists() and (HOME / "model/model.safetensors").exists()


def _group_sentences(text: str) -> Iterator[str]:
    """Join sentences into pieces long enough for natural intonation."""
    piece = ""
    for sentence in _SENTENCE_END.split(text):
        if piece and len(piece) + len(sentence) > _MAX_CHARS:
            yield piece
            piece = ""
        piece = f"{piece} {sentence}".strip()
    if piece:
        yield piece


class OmniVoiceTTS(SpeechEngine):
    def __init__(self, length_scale: float | None = None, fast: bool = False) -> None:
        if not is_installed():
            raise RuntimeError("OmniVoice is not set up. Run: bash scripts/setup-omnivoice.sh")
        command = [
            str(HOME / "venv/bin/python"),
            str(Path(__file__).with_name("omnivoice_worker.py")),
            "--model", str(HOME / "model"),
            "--ref-audio", str(_ASSETS / "bass.wav"),
            "--ref-text", (_ASSETS / "bass.txt").read_text(encoding="utf-8").strip(),
            "--steps", str(FAST_STEPS if fast else STEPS),
        ]
        if length_scale and length_scale != 1.0:
            command += ["--speed", str(1 / length_scale)]
        self._log = tempfile.TemporaryFile()
        self._worker = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log
        )
        try:
            (self.sample_rate,) = struct.unpack("<I", self._read(4))
        except BaseException:
            self.close()
            raise

    def _read(self, size: int) -> bytes:
        data = self._worker.stdout.read(size)
        if len(data) < size:
            self._worker.wait()
            self._log.seek(0)
            tail = self._log.read().decode("utf-8", "replace").strip()[-1500:]
            raise RuntimeError(f"OmniVoice stopped unexpectedly:\n{tail}")
        return data

    def synthesize(self, text: str) -> Iterator[PcmChunk]:
        for piece in _group_sentences(text):
            if not re.search(r"\w", piece):
                continue  # "* * *" and similar separators
            try:
                self._worker.stdin.write(json.dumps(piece).encode() + b"\n")
                self._worker.stdin.flush()
            except BrokenPipeError:
                pass  # the read below reports why the worker died
            (size,) = struct.unpack("<I", self._read(4))
            yield PcmChunk(pcm=self._read(size), sample_rate=self.sample_rate, channels=1)

    def close(self) -> None:
        """Stop the worker, which also frees the GPU memory."""
        if self._worker.poll() is None:
            self._worker.terminate()
            self._worker.wait()
        self._log.close()
