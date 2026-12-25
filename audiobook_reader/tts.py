"""Speech engine interface, and the Piper implementation of it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from piper import PiperVoice
from piper.config import SynthesisConfig
from piper.download_voices import download_voice

DEFAULT_VOICE = "pl_PL-bass-high"

# Split a chapter into paragraphs on blank lines (kept by the EPUB parser).
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class PcmChunk:
    pcm: bytes          # raw signed 16-bit little-endian PCM samples
    sample_rate: int
    channels: int


def _silence(seconds: float, sample_rate: int, channels: int) -> PcmChunk:
    """A chunk of digital silence (zeroed 16-bit PCM) of the given length."""
    n_samples = int(seconds * sample_rate) * channels
    return PcmChunk(pcm=b"\x00\x00" * n_samples, sample_rate=sample_rate, channels=channels)


class SpeechEngine:
    """Turns text into PCM. Subclasses implement :meth:`synthesize`."""

    def synthesize(self, text: str) -> Iterator[PcmChunk]:
        raise NotImplementedError

    def close(self) -> None:
        """Release resources held by the engine."""

    def synthesize_with_pauses(
        self,
        text: str,
        sentence_pause: float = 0.0,
        paragraph_pause: float = 0.0,
        on_progress: Callable[[float], None] | None = None,
    ) -> Iterator[PcmChunk]:
        """Synthesize ``text``, inserting silence between sentences and paragraphs.

        Engines render chunks with no gap between them, so the narrator otherwise
        sounds like it reads everything in a single breath.
        We add a short pause between sentences and a longer one between
        paragraphs. No pause is added before the first sentence or after the
        last, so chapters don't start or end with dead air. ``on_progress`` gets
        the finished fraction of the text after each paragraph.
        """
        # Skip paragraphs with nothing to say, like a "* * *" scene break.
        paragraphs = [p for p in _PARAGRAPH_SPLIT.split(text) if re.search(r"\w", p)]
        sample_rate: int | None = None
        channels = 1
        total_chars = sum(map(len, paragraphs))
        done_chars = 0

        for p_index, paragraph in enumerate(paragraphs):
            # Pause between paragraphs (needs format from an earlier chunk).
            if p_index > 0 and paragraph_pause > 0 and sample_rate is not None:
                yield _silence(paragraph_pause, sample_rate, channels)

            # Collapse intra-paragraph newlines so it is read as flowing prose.
            flat = " ".join(paragraph.split())
            for s_index, chunk in enumerate(self.synthesize(flat)):
                sample_rate, channels = chunk.sample_rate, chunk.channels
                if s_index > 0 and sentence_pause > 0:
                    yield _silence(sentence_pause, sample_rate, channels)
                yield chunk

            done_chars += len(paragraph)
            if on_progress is not None:
                on_progress(done_chars / total_chars)


def ensure_voice(voice: str, voices_dir: Path) -> Path:
    """Return the path to ``voice``'s .onnx model, downloading it if missing."""
    voices_dir.mkdir(parents=True, exist_ok=True)
    model_path = voices_dir / f"{voice}.onnx"
    if not model_path.exists() or not (voices_dir / f"{voice}.onnx.json").exists():
        download_voice(voice, voices_dir)
    return model_path


class PiperTTS(SpeechEngine):
    """Loads a Piper voice once and streams PCM audio chunks per call."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
        length_scale: float | None = None,
        speaker_id: int | None = None,
        use_cuda: bool = False,
    ) -> None:
        # use_cuda runs inference on an NVIDIA GPU via onnxruntime-gpu's
        # CUDAExecutionProvider. The CUDA/cuDNN libraries ship inside the
        # nvidia-* pip packages, so we ask onnxruntime to preload them before
        # building the session (otherwise it silently falls back to CPU).
        if use_cuda:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            # Quiet ORT's per-session Memcpy / node-placement warnings (3=ERROR).
            ort.set_default_logger_severity(3)

        self.voice = PiperVoice.load(str(model_path), config_path, use_cuda=use_cuda)

        # Record whether CUDA actually engaged so callers can warn on fallback.
        session = getattr(self.voice, "session", None)
        providers = session.get_providers() if session is not None else []
        self.using_cuda = "CUDAExecutionProvider" in providers
        # length_scale > 1.0 slows speech down; < 1.0 speeds it up.
        self._syn_config = SynthesisConfig(
            length_scale=length_scale,
            speaker_id=speaker_id,
        )

    def synthesize(self, text: str) -> Iterator[PcmChunk]:
        """Yield one PCM chunk per sentence (Piper splits sentences itself)."""
        for chunk in self.voice.synthesize(text, self._syn_config):
            yield PcmChunk(
                pcm=chunk.audio_int16_bytes,
                sample_rate=chunk.sample_rate,
                channels=chunk.sample_channels,
            )
