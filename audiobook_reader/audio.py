"""Encode streamed PCM audio to MP3 and write ID3 chapter tags."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import lameenc
from mutagen.id3 import ID3, TALB, TIT2, TPE1, TRCK, error as id3_error

from .tts import PcmChunk


def encode_pcm_to_mp3(
    chunks: Iterable[PcmChunk],
    out_path: Path,
    bitrate: int = 64,
    quality: int = 2,
) -> int:
    """Stream PCM ``chunks`` into an MP3 file. Returns total PCM bytes written.

    The encoder is configured lazily from the first chunk so the sample rate
    and channel count always match what Piper actually produced.
    """
    encoder: lameenc.Encoder | None = None
    pcm_bytes = 0

    with open(out_path, "wb") as mp3:
        for chunk in chunks:
            if encoder is None:
                encoder = lameenc.Encoder()
                encoder.set_bit_rate(bitrate)
                encoder.set_in_sample_rate(chunk.sample_rate)
                encoder.set_channels(chunk.channels)
                encoder.set_quality(quality)  # 0=best/slowest, 9=worst/fastest
            pcm_bytes += len(chunk.pcm)
            mp3.write(encoder.encode(chunk.pcm))
        if encoder is not None:
            mp3.write(encoder.flush())

    return pcm_bytes


def tag_mp3(
    path: Path,
    *,
    title: str,
    album: str,
    artist: str,
    track: int,
    total_tracks: int,
) -> None:
    """Write basic ID3v2 tags so audiobook players show chapter order."""
    try:
        tags = ID3(path)
    except id3_error:
        tags = ID3()

    tags.add(TIT2(encoding=3, text=title))
    tags.add(TALB(encoding=3, text=album))
    tags.add(TPE1(encoding=3, text=artist))
    tags.add(TRCK(encoding=3, text=f"{track}/{total_tracks}"))
    tags.save(path)
