"""Thin wrapper around Piper for offline, streaming speech synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from piper import PiperVoice
from piper.config import SynthesisConfig
from piper.download_voices import download_voice

DEFAULT_VOICE = "pl_PL-bass-high"


@dataclass
class PcmChunk:
    pcm: bytes          # raw signed 16-bit little-endian PCM samples
    sample_rate: int
    channels: int


def ensure_voice(voice: str, voices_dir: Path) -> Path:
    """Return the path to ``voice``'s .onnx model, downloading it if missing."""
    voices_dir.mkdir(parents=True, exist_ok=True)
    model_path = voices_dir / f"{voice}.onnx"
    if not model_path.exists() or not (voices_dir / f"{voice}.onnx.json").exists():
        download_voice(voice, voices_dir)
    return model_path


class PiperTTS:
    """Loads a Piper voice once and streams PCM audio chunks per call."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
        length_scale: float | None = None,
        speaker_id: int | None = None,
    ) -> None:
        self.voice = PiperVoice.load(str(model_path), config_path)
        # length_scale > 1.0 slows speech down; < 1.0 speeds it up.
        self._syn_config = SynthesisConfig(
            length_scale=length_scale,
            speaker_id=speaker_id,
        )

    def synthesize(self, text: str) -> Iterator[PcmChunk]:
        for chunk in self.voice.synthesize(text, self._syn_config):
            yield PcmChunk(
                pcm=chunk.audio_int16_bytes,
                sample_rate=chunk.sample_rate,
                channels=chunk.sample_channels,
            )
